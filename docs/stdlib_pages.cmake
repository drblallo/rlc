# Compares the pages of the standard library in PAGES with those that rlc-doc
# wrote in GENERATED for the modules in STDLIB, or replaces them with UPDATE.

file(GLOB_RECURSE modules RELATIVE ${STDLIB} ${STDLIB}/*.rl)
file(GLOB_RECURSE pages RELATIVE ${PAGES} ${PAGES}/*.md)
# the list of the modules, which is not about any of them
list(APPEND modules modules.rl)
set(stale)
foreach(module ${modules})
	string(REGEX REPLACE "[.]rl$" ".md" page "${module}")
	list(REMOVE_ITEM pages "${page}")
	if (UPDATE)
		configure_file(${GENERATED}/${page} ${PAGES}/${page} COPYONLY)
		continue()
	endif()
	execute_process(
		COMMAND ${CMAKE_COMMAND} -E compare_files --ignore-eol ${GENERATED}/${page} ${PAGES}/${page}
		RESULT_VARIABLE differs OUTPUT_QUIET ERROR_QUIET)
	if (differs)
		list(APPEND stale "${page}")
	endif()
endforeach()

# pages of modules that are gone
if (UPDATE)
	foreach(page ${pages})
		file(REMOVE ${PAGES}/${page})
	endforeach()
else()
	list(APPEND stale ${pages})
endif()

if (stale)
	list(JOIN stale "\n  " stale)
	message(FATAL_ERROR "These pages differ from the comments of the standard library. Build the target update_stdlibdoc:\n  ${stale}")
endif()
