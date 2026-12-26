/*
Copyright 2024 Massimo Fioravanti

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

	 http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

#include <string>
#include <vector>

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ToolOutputFile.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "rlc/parser/Parser.hpp"

using namespace llvm;

static llvm::cl::OptionCategory Category("rlc-option options");

static cl::opt<std::string> InputFilePath(
		cl::Positional, cl::desc("<input-file>"), cl::init("-"), cl::cat(Category));

static cl::opt<bool> createDirectories(
		"create-dirs",
		cl::desc("create the non existing directories to the output files"),
		cl::init(false),
		cl::cat(Category));

static cl::opt<std::string> OutputFilePath(
		"o", cl::desc("<output-file>"), cl::init("-"), cl::cat(Category));

static cl::opt<std::string> ModuleName(
		"module-name",
		cl::desc(
				"name used to import the file, as collections.vector. By default "
				"it is the name of the file"),
		cl::init(""),
		cl::cat(Category));

static cl::opt<std::string> SourceUrl(
		"source-url",
		cl::desc("address of the source of the file, which the page links"),
		cl::init(""),
		cl::cat(Category));

static cl::opt<bool> Undocumented(
		"undocumented",
		cl::desc(
				"instead of a page, list the public declarations that have no "
				"comment"),
		cl::init(false),
		cl::cat(Category));

using Lines = llvm::SmallVector<llvm::StringRef>;

static bool isBlank(llvm::StringRef line) { return line.trim().empty(); }

static bool isComment(llvm::StringRef line)
{
	return line.ltrim().starts_with("#");
}

static size_t indentation(llvm::StringRef line)
{
	return line.size() - line.ltrim().size();
}

// The text of a section comment, as "# ---- colors", or an empty string.
static llvm::StringRef sectionTitle(llvm::StringRef line)
{
	if (not line.consume_front("# ---"))
		return "";
	return line.ltrim('-').trim();
}

// The text of comment lines, without the # they start with. License headers
// are not documentation.
static std::vector<std::string> commentText(llvm::ArrayRef<llvm::StringRef> in)
{
	std::vector<std::string> out;
	for (auto line : in)
	{
		auto text = line.ltrim().ltrim('#').rtrim();
		if (text.contains("Copyright ") or text.contains("SPDX-License"))
			return {};
		text.consume_front(" ");
		out.push_back(text.str());
	}
	while (not out.empty() and isBlank(out.back()))
		out.pop_back();
	while (not out.empty() and isBlank(out.front()))
		out.erase(out.begin());
	return out;
}

// Escapes what markdown would not show as it is written, outside of `code`.
static std::string escapeProse(llvm::StringRef line)
{
	std::string out;
	bool inCode = false;
	for (size_t i = 0; i < line.size(); i++)
	{
		char c = line[i];
		if (c == '`')
			inCode = not inCode;
		bool startsWord = i == 0 or not llvm::isAlnum(line[i - 1]);
		if (not inCode and
				(llvm::StringRef("<*[]\\").contains(c) or (c == '_' and startsWord) or
				 (i == 0 and (c == '>' or c == '#'))))
			out += '\\';
		out += c;
	}
	return out;
}

// Comments are paragraphs of text. What is indented by four spaces or more is
// an example.
static void printProse(
		const std::vector<std::string> &text, llvm::raw_ostream &OS)
{
	for (size_t i = 0; i < text.size();)
	{
		if (indentation(text[i]) < 4 or isBlank(text[i]))
		{
			OS << escapeProse(text[i]) << "\n";
			i++;
			continue;
		}
		size_t end = i;
		size_t margin = indentation(text[i]);
		for (size_t j = i; j < text.size(); j++)
		{
			if (isBlank(text[j]))
				continue;
			if (indentation(text[j]) < 4)
				break;
			margin = std::min(margin, indentation(text[j]));
			end = j + 1;
		}
		if (i != 0 and not isBlank(text[i - 1]))
			OS << "\n";
		OS << "```rlc\n";
		for (; i < end; i++)
			OS << llvm::StringRef(text[i]).drop_front(
								std::min(margin, text[i].size()))
				 << "\n";
		OS << "```\n";
		if (end < text.size() and not isBlank(text[end]))
			OS << "\n";
	}
	if (not text.empty())
		OS << "\n";
}

enum class Kind
{
	function,
	constant,
	type
};

struct Declaration
{
	Kind kind;
	std::string name;
	size_t line;
	// what is shown as code
	std::vector<std::string> code;
	std::vector<std::string> comment;
	std::vector<Declaration> methods;
};

struct Section
{
	std::string title;
	std::vector<std::string> comment;
	std::vector<Declaration> declarations;
};

// Declarations are shown as they are written. The parser tells which there
// are and where, and the rest is read from the text of the file.
class Source
{
	public:
	explicit Source(llvm::StringRef text) { text.split(lines, '\n'); }

	const Lines &getLines() const { return lines; }

	// the line where the declaration of op starts
	size_t startOf(mlir::Operation *op) const
	{
		static const llvm::StringSet<> keywords = { "fun", "gen",			 "ext",
																								"cls", "enum",		 "trait",
																								"act", "const",		 "using",
																								"map", "subaction" };
		auto loc = op->getLoc()->findInstanceOf<mlir::FileLineColLoc>();
		size_t line = std::min<size_t>(loc.getLine(), lines.size()) - 1;
		auto keyword = [&](size_t i) {
			return lines[i].ltrim().take_while(
					[](char c) { return llvm::isAlpha(c); });
		};
		size_t start = line;
		while (start != 0 and
					 (isComment(lines[start]) or not keywords.contains(keyword(start))))
			start--;
		return keywords.contains(keyword(start)) ? start : line;
	}

	std::vector<std::string> commentAbove(size_t line) const
	{
		while (line != 0 and lines[line - 1].ltrim().starts_with("@"))
			line--;
		size_t begin = line;
		while (begin != 0 and isComment(lines[begin - 1]) and
					 sectionTitle(lines[begin - 1]).empty())
			begin--;
		return commentText(llvm::ArrayRef(lines).slice(begin, line - begin));
	}

	// The declaration without its body, which can have preconditions on more
	// lines.
	std::vector<std::string> signature(size_t line) const
	{
		std::vector<std::string> out;
		size_t margin = indentation(lines[line]);
		int depth = 0;
		for (; line < lines.size(); line++)
		{
			auto text = lines[line].rtrim();
			char quote = 0;
			for (size_t i = 0; i < text.size(); i++)
			{
				char c = text[i];
				if (quote != 0)
				{
					if (c == '\\')
						i++;
					else if (c == quote)
						quote = 0;
				}
				else if (c == '"' or c == '\'')
					quote = c;
				else if (c == '#')
				{
					text = text.take_front(i).rtrim();
					break;
				}
				else if (llvm::StringRef("([{").contains(c))
					depth++;
				else if (llvm::StringRef(")]}").contains(c))
					depth--;
			}
			out.push_back(text.drop_front(std::min(margin, indentation(text))).str());
			if (depth <= 0)
				break;
		}
		auto last = llvm::StringRef(out.back());
		last.consume_back(":");
		out.back() = last.rtrim().str();
		return out;
	}

	// the line after the last one of the body of a declaration
	size_t endOf(size_t line) const
	{
		size_t margin = indentation(lines[line]);
		size_t end = line + 1;
		for (size_t i = line + 1; i < lines.size(); i++)
		{
			if (isBlank(lines[i]))
				continue;
			if (indentation(lines[i]) <= margin)
				break;
			end = i + 1;
		}
		return end;
	}

	// the whole declaration
	std::vector<std::string> block(size_t line) const
	{
		std::vector<std::string> out;
		for (size_t i = line; i != endOf(line); i++)
			out.push_back(lines[i].rtrim().str());
		return out;
	}

	// The header of a class and its public fields. A class without fields has
	// a field named unused, which is not shown either.
	std::vector<std::string> fields(size_t line) const
	{
		auto out = signature(line);
		size_t first = line + out.size();
		size_t end = endOf(line);
		while (first < end and isBlank(lines[first]))
			first++;
		if (first >= end)
			return out;
		size_t margin = indentation(lines[first]);
		std::vector<std::string> pending;
		std::vector<std::string> shown;
		for (size_t i = first; i < end; i++)
		{
			auto text = lines[i].trim();
			if (text.empty())
			{
				pending.clear();
				continue;
			}
			if (indentation(lines[i]) > margin)
				continue;
			if (isComment(text))
			{
				pending.push_back(text.str());
				continue;
			}
			auto name = text.split('#').first.rtrim().rtrim('.');
			name = name.substr(name.find_last_of(" >]") + 1);
			bool isFunction =
					text.starts_with("fun") and
					(text.size() > 3 and (text[3] == ' ' or text[3] == '<'));
			if (not isFunction and not name.starts_with("_") and name != "unused")
			{
				llvm::append_range(shown, pending);
				shown.push_back(text.str());
			}
			pending.clear();
			// a precondition can end with a line of its own
			if (isFunction)
				i += signature(i).size() - 1;
		}
		if (shown.empty())
			return out;
		out.back() += ":";
		for (auto &field : shown)
			out.push_back("    " + field);
		return out;
	}

	private:
	Lines lines;
};

static Declaration declare(
		const Source &source, Kind kind, llvm::StringRef name, size_t line)
{
	return Declaration{
		kind, name.str(), line, source.signature(line), source.commentAbove(line),
		{}
	};
}

// What op declares, unless it is private or not a declaration.
static bool readDeclaration(
		const Source &source, mlir::Operation &op, std::vector<Declaration> &out)
{
	using namespace mlir::rlc;
	auto add = [&](Kind kind, llvm::StringRef name) -> Declaration * {
		if (name.starts_with("_"))
			return nullptr;
		out.push_back(declare(source, kind, name, source.startOf(&op)));
		return &out.back();
	};

	if (auto header = op.getAttrOfType<mlir::StringAttr>("map_header"))
	{
		if (auto *map = add(Kind::type, header.getValue()))
			map->code = source.block(map->line);
	}
	else if (op.hasAttr("map_row"))
		return false;
	else if (auto function = mlir::dyn_cast<FunctionOp>(op))
	{
		if (not function.isInternal())
			add(Kind::function, function.getUnmangledName());
	}
	else if (auto function = mlir::dyn_cast<CompileTimeFunctionOp>(op))
		add(Kind::function, function.getUnmangledName());
	else if (auto action = mlir::dyn_cast<ActionFunction>(op))
	{
		auto *shown = add(Kind::type, action.getUnmangledName());
		if (shown == nullptr)
			return true;
		shown->code.back() += ":";
		action.walk([&](ActionStatement statement) {
			auto line = source.startOf(statement);
			for (auto &comment : source.commentAbove(line))
				shown->code.push_back("    # " + comment);
			for (auto &text : source.signature(line))
				shown->code.push_back("    " + text);
		});
		if (llvm::StringRef(shown->code.back()).ends_with(":"))
			shown->code.back().pop_back();
	}
	else if (auto declaration = mlir::dyn_cast<ClassDeclaration>(op))
	{
		auto *shown = add(Kind::type, declaration.getName());
		if (shown == nullptr)
			return true;
		shown->code = source.fields(shown->line);
		for (auto method : declaration.getBody().getOps<FunctionOp>())
			if (not method.isInternal())
				shown->methods.push_back(declare(
						source,
						Kind::function,
						method.getUnmangledName(),
						source.startOf(method)));
	}
	else if (auto trait = mlir::dyn_cast<UncheckedTraitDefinition>(op))
	{
		if (auto *shown = add(Kind::type, trait.getName()))
			shown->code = source.block(shown->line);
	}
	else if (auto declaration = mlir::dyn_cast<EnumDeclarationOp>(op))
	{
		if (auto *shown = add(Kind::type, declaration.getName()))
			shown->code = source.block(shown->line);
	}
	else if (auto alias = mlir::dyn_cast<TypeAliasOp>(op))
		add(Kind::type, alias.getName());
	else if (auto constant = mlir::dyn_cast<ConstantGlobalOp>(op))
		add(Kind::constant, constant.getName());
	else
		return false;
	return true;
}

static void printCode(
		const std::vector<std::string> &code, llvm::raw_ostream &OS)
{
	for (auto &line : code)
		OS << line << "\n";
}

// A block of code and its description for each function. Those without a
// description are shown together, and overloads follow the first of them.
static void printFunctions(
		llvm::ArrayRef<const Declaration *> functions, llvm::raw_ostream &OS)
{
	for (size_t i = 0; i < functions.size();)
	{
		auto &first = *functions[i];
		OS << "```rlc\n";
		printCode(first.code, OS);
		size_t next = i + 1;
		while (next < functions.size() and functions[next]->comment.empty() and
					 (first.comment.empty() or functions[next]->name == first.name))
			printCode(functions[next++]->code, OS);
		OS << "```\n\n";
		printProse(first.comment, OS);
		i = next;
	}
}

static void printSection(const Section &section, llvm::raw_ostream &OS)
{
	if (section.declarations.empty() and section.comment.empty())
		return;
	std::string heading = "##";
	if (not section.title.empty())
	{
		auto title = section.title;
		title[0] = llvm::toUpper(title[0]);
		OS << heading << " " << escapeProse(title) << "\n\n";
		heading += "#";
	}
	printProse(section.comment, OS);

	llvm::SmallVector<const Declaration *> constants;
	llvm::SmallVector<const Declaration *> functions;
	bool hasTypes = false;
	for (auto &declaration : section.declarations)
	{
		if (declaration.kind == Kind::constant)
			constants.push_back(&declaration);
		else if (declaration.kind == Kind::function)
			functions.push_back(&declaration);
		else
			hasTypes = true;
	}

	if (not constants.empty())
	{
		OS << heading << " Constants\n\n";
		printFunctions(constants, OS);
	}
	for (auto &declaration : section.declarations)
	{
		if (declaration.kind != Kind::type)
			continue;
		OS << heading << " " << escapeProse(declaration.name) << "\n\n```rlc\n";
		printCode(declaration.code, OS);
		OS << "```\n\n";
		printProse(declaration.comment, OS);
		if (declaration.methods.empty())
			continue;
		OS << heading << "# Methods of " << escapeProse(declaration.name) << "\n\n";
		llvm::SmallVector<const Declaration *> methods;
		for (auto &method : declaration.methods)
			methods.push_back(&method);
		printFunctions(methods, OS);
	}
	if (functions.empty())
		return;
	if (section.title.empty() or hasTypes or not constants.empty())
		OS << heading << " Functions\n\n";
	printFunctions(functions, OS);
}

// The first comment that is not about a declaration describes the module.
static std::vector<std::string> moduleComment(const Source &source)
{
	auto &lines = source.getLines();
	for (size_t i = 0; i < lines.size();)
	{
		if (isBlank(lines[i]) or lines[i].starts_with("import"))
		{
			i++;
			continue;
		}
		if (not lines[i].starts_with("#") or not sectionTitle(lines[i]).empty())
			break;
		size_t begin = i;
		while (i < lines.size() and lines[i].starts_with("#"))
			i++;
		auto text = commentText(llvm::ArrayRef(lines).slice(begin, i - begin));
		if (text.empty())
			continue;
		if (i < lines.size() and not isBlank(lines[i]) and
				not lines[i].starts_with("import"))
			break;
		return text;
	}
	return {};
}

// The declarations of the file, by the section comments they follow.
static std::vector<Section> readSections(
		const Source &source, mlir::ModuleOp ast)
{
	std::vector<Section> sections(1);
	std::vector<size_t> starts = { 0 };
	auto &lines = source.getLines();
	for (size_t i = 0; i < lines.size(); i++)
	{
		auto title = sectionTitle(lines[i]);
		if (title.empty())
			continue;
		size_t end = i + 1;
		while (end < lines.size() and lines[end].starts_with("#"))
			end++;
		Section section;
		section.title = title.str();
		// otherwise it is about the declaration that follows
		if (end == lines.size() or isBlank(lines[end]))
			section.comment =
					commentText(llvm::ArrayRef(lines).slice(i + 1, end - i - 1));
		sections.push_back(std::move(section));
		starts.push_back(i);
	}

	for (auto &op : *ast.getBody())
	{
		std::vector<Declaration> found;
		if (not readDeclaration(source, op, found) or found.empty())
			continue;
		size_t section =
				llvm::upper_bound(starts, found.front().line) - starts.begin() - 1;
		sections[section].declarations.push_back(std::move(found.front()));
	}
	return sections;
}

static void printUndocumented(
		const std::vector<Section> &sections, bool hasModuleComment)
{
	auto print = [](size_t line, const llvm::Twine &what) {
		outs() << InputFilePath << ":" << line + 1 << ": " << what << "\n";
	};
	auto oneLine = [](const Declaration &declaration) {
		std::string out;
		for (auto &line : declaration.code)
			out += (out.empty() ? "" : " ") + llvm::StringRef(line).trim().str();
		return out;
	};
	if (not hasModuleComment)
		print(0, "the module");
	for (auto &section : sections)
	{
		llvm::StringRef documented;
		for (auto &declaration : section.declarations)
		{
			bool isOverload =
					declaration.kind == Kind::function and declaration.name == documented;
			if (not declaration.comment.empty())
				documented = declaration.name;
			else if (not isOverload)
				print(
						declaration.line,
						declaration.kind == Kind::type ? declaration.code.front()
																					 : oneLine(declaration));
			llvm::StringRef documentedMethod;
			for (auto &method : declaration.methods)
			{
				if (not method.comment.empty())
					documentedMethod = method.name;
				else if (method.name != documentedMethod)
					print(method.line, declaration.name + ": " + oneLine(method));
			}
		}
	}
}

int main(int argc, char *argv[])
{
	llvm::cl::HideUnrelatedOptions(Category);
	cl::ParseCommandLineOptions(argc, argv);

	mlir::MLIRContext context(mlir::MLIRContext::Threading::DISABLED);
	mlir::DialectRegistry registry;
	registry.insert<mlir::BuiltinDialect, mlir::rlc::RLCDialect>();
	context.appendDialectRegistry(registry);
	context.loadAllAvailableDialects();

	auto buffer = llvm::MemoryBuffer::getFileOrSTDIN(InputFilePath);
	if (!buffer)
	{
		errs() << "failed to open " << InputFilePath << "\n";
		return -1;
	}

	auto text = buffer.get()->getBuffer().str();
	rlc::Parser parser(&context, text, InputFilePath);

	auto ast = mlir::ModuleOp::create(
			mlir::FileLineColLoc::get(&context, InputFilePath, 0, 0), InputFilePath);
	auto maybeAst = parser.system(ast);
	if (!maybeAst)
	{
		errs() << "failed to parse " << InputFilePath << "\n";
		return -1;
	}

	Source source(text);
	auto sections = readSections(source, ast);
	auto comment = moduleComment(source);
	if (Undocumented)
	{
		printUndocumented(sections, not comment.empty());
		return 0;
	}

	auto pathToDir = llvm::sys::path::parent_path(OutputFilePath);
	if (createDirectories && OutputFilePath != "-")
	{
		auto error_code = llvm::sys::fs::create_directories(pathToDir);
		if (error_code)
		{
			ExitOnError exitOnError;
			exitOnError(llvm::errorCodeToError(error_code));
			return -1;
		}
	}

	std::error_code EC;
	llvm::ToolOutputFile output(OutputFilePath, EC, llvm::sys::fs::OF_None);
	if (EC)
	{
		errs() << "failed to open " << OutputFilePath << ": " << EC.message()
					 << "\n";
		return -1;
	}
	std::string page;
	llvm::raw_string_ostream OS(page);

	std::string name = ModuleName;
	if (name.empty())
		name = llvm::sys::path::stem(InputFilePath).str();

	OS << "# " << escapeProse(name) << "\n\n";
	printProse(comment, OS);
	OS << "```rlc\nimport " << name << "\n```\n\n";
	auto imports = llvm::to_vector(ast.getOps<mlir::rlc::Import>());
	if (not imports.empty())
	{
		OS << "It also imports ";
		llvm::interleaveComma(imports, OS, [&](mlir::rlc::Import op) {
			OS << "`" << op.getText() << "`";
		});
		OS << ".\n\n";
	}
	if (not SourceUrl.empty())
		OS << "[Source](" << SourceUrl << ")\n\n";

	for (auto &section : sections)
		printSection(section, OS);

	output.os() << llvm::StringRef(page).rtrim() << "\n";
	output.keep();
	return 0;
}
