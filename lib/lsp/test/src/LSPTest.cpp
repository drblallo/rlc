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

#include <set>

#include "gtest/gtest.h"
#include "rlc/lsp/LSP.hpp"

TEST(LSPTest, exampleTest) { EXPECT_EQ(5, 5); }

TEST(LSPTest, generatedActionInMap)
{
	using namespace mlir::rlc::lsp;
	LSPContext context;
	LSPModuleInfo file(
			"actions.rl",
			"cls<T> Handler:\n"
			"    T value\n"
			"map interaction:\n"
			"    Int -> Handler<GameMark>\n"
			"@classes\n"
			"act play() -> Game:\n"
			"    act mark(Int x)\n",
			1,
			context);
	llvm::lsp::Position cursor(3, 21);
	ASSERT_NE(file.getOperation(cursor), nullptr);
	std::vector<llvm::lsp::Location> locations;
	file.getLocationsOf(cursor, locations);
	ASSERT_EQ(locations.size(), 1u);
	EXPECT_EQ(locations.front().range.start.line, 6);
}

TEST(LSPTest, functionTemplateArgument)
{
	using namespace mlir::rlc::lsp;
	LSPContext context;
	LSPModuleInfo file(
			"callbacks.rl",
			"cls<Function F> Callback:\n"
			"    Bool unused\n"
			"fun pick(Int i):\n"
			"    return\n"
			"using Select = Callback<pick>\n"
			"map interaction:\n"
			"    Int -> Callback<pick>\n",
			1,
			context);
	for (auto cursor : { llvm::lsp::Position(4, 25), llvm::lsp::Position(6, 21) })
	{
		ASSERT_NE(file.getOperation(cursor), nullptr);
		std::vector<llvm::lsp::Location> locations;
		file.getLocationsOf(cursor, locations);
		ASSERT_EQ(locations.size(), 1u);
		EXPECT_EQ(locations.front().range.start.line, 2);
	}
}

static constexpr const char* constrainedParameters =
		"cls Circle:\n"
		"    Bool unused\n"
		"enum Language:\n"
		"    python\n"
		"    ruby\n"
		"trait<T> Shape:\n"
		"    fun area(T shape) -> Int\n"
		"cls<Exactly<Circle> K, Shape S> Named:\n"
		"    K kind\n"
		"map shape_of -> Exactly<Circle>:\n"
		"    for<T> T -> Circle\n"
		"trait<Language L, T> Emittable:\n"
		"    fun emit(T shape) -> Int\n";

TEST(LSPTest, definitionOfConstraints)
{
	using namespace mlir::rlc::lsp;
	LSPContext context;
	LSPModuleInfo file("constraints.rl", constrainedParameters, 1, context);
	auto lineOf = [&](llvm::lsp::Position cursor) {
		std::vector<llvm::lsp::Location> locations;
		file.getLocationsOf(cursor, locations);
		return locations.size() == 1 ? locations.front().range.start.line : -1;
	};
	// the class and the trait before the parameters, and the class of the map
	EXPECT_EQ(lineOf({ 7, 14 }), 0);
	EXPECT_EQ(lineOf({ 7, 26 }), 5);
	EXPECT_EQ(lineOf({ 9, 26 }), 0);
	EXPECT_EQ(lineOf({ 11, 8 }), 2);
}

TEST(LSPTest, renameInConstraints)
{
	using namespace mlir::rlc::lsp;
	LSPContext context;
	auto uri = llvm::cantFail(
			llvm::lsp::URIForFile::fromFile("/constraints.rl"));
	auto renamed = [&](llvm::lsp::Position cursor) {
		RLCServer server(context);
		std::vector<llvm::lsp::Diagnostic> diagnostics;
		server.addOrUpdateDocument(uri, constrainedParameters, 1, diagnostics);
		EXPECT_TRUE(diagnostics.empty());
		std::set<std::pair<int, std::string>> edits;
		for (auto& file : server.rename(uri, "Other", cursor).changes)
			for (auto& edit : file.second)
				edits.insert({ edit.range.start.line, edit.newText });
		return edits;
	};
	using Edits = std::set<std::pair<int, std::string>>;
	EXPECT_EQ(
			renamed({ 0, 6 }),
			(Edits{ { 0, "Other" },
							{ 7, "Exactly<Other>" },
							{ 9, "Exactly<Other>" },
							{ 10, "Other" } }));
	EXPECT_EQ(renamed({ 2, 7 }), (Edits{ { 2, "Other" }, { 11, "Other" } }));
}
