#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "rlc/dialect/SymbolTable.h"

namespace mlir::rlc
{
	class CompileTimeEvaluator;
	class ReturnTypeStatement;

	// Exactly<Name>, written where a trait goes, accepts the class Name whatever
	// its template arguments are. It is kept as the name of a trait.
	inline constexpr llvm::StringLiteral exactlyName = "Exactly";
	std::string exactlyTrait(llvm::StringRef cls);
	// The Name of Exactly<Name>, or an empty string when trait is not that.
	llvm::StringRef exactlyClass(llvm::StringRef trait);
	// Whether the class of Exactly<Name> is declared. Reports it otherwise.
	mlir::LogicalResult checkExactlyClass(
			mlir::ModuleOp module, llvm::StringRef cls, mlir::Location location);

	// Whether type is a class that asks something of its template arguments
	// that is not already known to hold.
	bool hasRequirements(mlir::Type type);

	// Whether the class of type asks that its template argument at index
	// implements trait.
	bool classRequires(mlir::Type type, size_t index, TraitMetaType trait);

	// The trait that the declaration of cls writes before parameter, or an empty
	// string.
	llvm::StringRef requiredTrait(mlir::Type cls, mlir::Type parameter);

	// Whether type can be checked, which is when it does not depend on template
	// parameters or on calls that are not evaluated yet.
	bool canCheckRequirements(mlir::Type type);

	// Checks that the template arguments of type implement the traits that its
	// class asks for. When emitErrors is set reports at location those that do
	// not.
	mlir::LogicalResult checkRequirements(
			mlir::ModuleOp module,
			mlir::Type type,
			mlir::Location location,
			ValueTable& table,
			bool emitErrors = true);

	// Checks the assumptions written before statement on the type it returned.
	// Evaluating their own types would repeat the calls inside of them, which
	// takes exponential time with nested rules.
	mlir::LogicalResult checkReturnedType(
			CompileTimeEvaluator& evaluator,
			ReturnTypeStatement statement,
			mlir::Type result);

	// Finds the traits that maps ask of what their rules give, as in
	// map to_scene -> Widget.
	mlir::LogicalResult collectMapTraits(mlir::ModuleOp module);

	// Emits a RequireOp for each of the types at the insertion point, and
	// empties the list. With onlyConcrete, skips those that depend on template
	// parameters.
	void emitRequirements(
			mlir::OpBuilder& builder,
			PendingRequirements& pending,
			bool onlyConcrete = false);

	// Checks and erases the RequireOps in op, included op itself. What still
	// depends on template parameters is left. With skipBranches, so is what is
	// in a branch, which may be removed later. Without it, a type reported
	// before is not reported again, since one mistake is repeated by all the
	// templates it goes through. onError is called after each new error.
	mlir::LogicalResult checkAndEraseRequirements(
			mlir::ModuleOp module,
			mlir::Operation* op,
			ValueTable& table,
			bool skipBranches,
			llvm::function_ref<void()> onError = [] {});
}	 // namespace mlir::rlc
