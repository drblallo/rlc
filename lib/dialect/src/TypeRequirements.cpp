#include "rlc/dialect/TypeRequirements.hpp"

#include "TemplateArguments.hpp"
#include "rlc/dialect/CompileTimeEvaluator.hpp"
#include "rlc/dialect/Dialect.h"
#include "rlc/dialect/Operations.hpp"
#include "rlc/dialect/TypeSubstitution.hpp"

namespace mlir::rlc
{
	static RLCDialect& dialectOf(mlir::Type type)
	{
		return *type.getContext()->getLoadedDialect<RLCDialect>();
	}

	static const RLCDialect::ClassRequirements* requirementsOf(mlir::Type type)
	{
		auto cls = mlir::dyn_cast<ClassType>(type);
		if (not cls)
			return nullptr;
		auto& all = dialectOf(type).classRequirements;
		auto iter = all.find(cls.getName());
		return iter == all.end() ? nullptr : &iter->second;
	}

	// calls f with each thing that type asks, after replacing the parameters of
	// its class with its arguments
	template<typename F>
	static bool allRequirements(mlir::Type type, F&& f)
	{
		const auto* requirements = requirementsOf(type);
		if (requirements == nullptr)
			return true;
		llvm::SmallVector<mlir::Type> bindings;
		if (not bindTemplateArguments(
						requirements->parameters,
						mlir::cast<ClassType>(type).getExplicitTemplateParameters(),
						bindings))
			return true;
		TypeSubstitution substitution(requirements->parameters, bindings);
		return llvm::all_of(requirements->required, [&](const auto& required) {
			return f(substitution.apply(required.type), required.trait);
		});
	}

	bool hasRequirements(mlir::Type type)
	{
		if (requirementsOf(type) == nullptr or
				dialectOf(type).satisfiedRequirements.contains(type))
			return false;
		// a parameter constrained by the same trait respects it
		return not allRequirements(
				type, [](mlir::Type argument, mlir::StringAttr trait) {
					if (trait == nullptr)
						return not hasRequirements(argument);
					auto parameter = mlir::dyn_cast<TemplateParameterType>(argument);
					return parameter and parameter.getTrait() and
								 parameter.getTrait().getName() == trait.getValue();
				});
	}

	bool classRequires(mlir::Type type, size_t index, TraitMetaType trait)
	{
		const auto* requirements = requirementsOf(type);
		return requirements != nullptr and
					 llvm::any_of(requirements->required, [&](const auto& required) {
						 return required.trait != nullptr and
										required.trait.getValue() == trait.getName() and
										required.type == requirements->parameters[index];
					 });
	}

	llvm::StringRef requiredTrait(mlir::Type cls, mlir::Type parameter)
	{
		if (const auto* requirements = requirementsOf(cls))
			for (const auto& required : requirements->required)
				if (required.trait != nullptr and required.type == parameter)
					return required.trait.getValue();
		return "";
	}

	bool canCheckRequirements(mlir::Type type)
	{
		if (isTemplateType(type).succeeded())
			return false;
		bool evaluated = true;
		type.walk([&](TypeCallType call) { evaluated &= call.getResult() != nullptr; });
		return evaluated;
	}

	static void explain(
			mlir::ModuleOp module,
			mlir::Type type,
			mlir::Type argument,
			TraitMetaType trait,
			mlir::Location location,
			ValueTable& table)
	{
		auto article =
				llvm::StringRef("AEIOU").contains(trait.getName().front())
						? "an"
						: "a";
		mlir::emitError(location)
				<< prettyType(argument) << " is not " << article << " " << trait.getName().str()
				<< ", so it cannot be an argument of "
				<< mlir::cast<ClassType>(type).getName();
		for (auto decl : module.getOps<ClassDeclaration>())
			if (decl.getName() == mlir::cast<ClassType>(type).getName())
			{
				mlir::emitRemark(decl.getLoc()) << "Declared here";
				break;
			}
	}

	mlir::LogicalResult checkRequirements(
			mlir::ModuleOp module,
			mlir::Type type,
			mlir::Location location,
			ValueTable& table,
			bool emitErrors)
	{
		if (requirementsOf(type) == nullptr or
				dialectOf(type).satisfiedRequirements.contains(type))
			return mlir::success();

		bool satisfied = allRequirements(
				type, [&](mlir::Type argument, mlir::StringAttr name) {
					if (name == nullptr)
						return checkRequirements(
											 module, argument, location, table, emitErrors)
								.succeeded();
					TraitMetaType trait;
					for (auto definition : module.getOps<TraitDefinition>())
						if (definition.getMetaType().getName() == name.getValue())
							trait = definition.getMetaType();
					if (not trait)
					{
						mlir::emitError(location) << "No known trait named " << name.str();
						return false;
					}
					llvm::SmallVector<mlir::Type> elements = { argument };
					if (auto pack = mlir::dyn_cast<TypePackType>(argument))
						elements = llvm::to_vector(pack.getElements());
					for (auto element : elements)
						if (trait.typeRespectsTrait(location, element, table).failed())
						{
							if (emitErrors)
								explain(module, type, element, trait, location, table);
							return false;
						}
					return true;
				});
		if (satisfied)
			dialectOf(type).satisfiedRequirements.insert(type);
		return mlir::success(satisfied);
	}

	void emitRequirements(
			mlir::OpBuilder& builder, PendingRequirements& pending, bool onlyConcrete)
	{
		llvm::DenseSet<mlir::Type> emitted;
		for (auto [location, type] : pending)
		{
			if (onlyConcrete and not canCheckRequirements(type))
				continue;
			if (not emitted.insert(type).second)
				continue;
			markSynthetic(RequireOp::create(builder, location, type));
		}
		pending.clear();
	}

	mlir::LogicalResult checkAndEraseRequirements(
			mlir::ModuleOp module,
			mlir::Operation* root,
			ValueTable& table,
			bool skipBranches,
			llvm::function_ref<void()> onError)
	{
		llvm::SmallVector<RequireOp> found;
		root->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation* op) {
			if (skipBranches and mlir::isa<IfStatement>(op))
				return mlir::WalkResult::skip();
			if (auto require = mlir::dyn_cast<RequireOp>(op))
				if (canCheckRequirements(require.getRequired()))
					found.push_back(require);
			return mlir::WalkResult::advance();
		});
		auto result = mlir::success();
		for (auto require : found)
		{
			auto type = require.getRequired();
			auto& reported = dialectOf(type).reportedRequirements;
			bool known = reported.contains(type) and not skipBranches;
			if (known or
					checkRequirements(module, type, require.getLoc(), table).failed())
			{
				result = mlir::failure();
				if (not known)
					onError();
				reported.insert(type);
			}
			// the rules of a map are evaluated again after this
			if (not require->getParentOfType<CompileTimeFunctionOp>())
				require->erase();
		}
		return result;
	}

	// The interpreter and the evaluation of compile time functions arrive here
	// once they know the types.
	mlir::LogicalResult RequireOp::evaluate(CompileTimeEvaluator& evaluator)
	{
		auto type = evaluator.instantiate(getRequired(), getLoc());
		if (mlir::failed(type))
			return mlir::failure();
		if (not canCheckRequirements(*type))
			return mlir::success();
		auto module = evaluator.getModule();
		auto& table = evaluator.getSymbolTable();
		if (checkRequirements(module, *type, getLoc(), table, false).succeeded())
			return mlir::success();
		// While some signatures are not known, such as those that use the types
		// generated by actions, a missing function may appear later. The
		// assumption is checked after that.
		for (auto fun : module.getOps<FunctionOp>())
			if (not fun.hasResolvedSignature())
			{
				mlir::OpBuilder builder(module.getContext());
				builder.setInsertionPointToEnd(module.getBody());
				markSynthetic(RequireOp::create(builder, getLoc(), *type));
				return mlir::success();
			}
		return checkRequirements(module, *type, getLoc(), table);
	}
}	 // namespace mlir::rlc
