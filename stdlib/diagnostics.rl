# Errors that generators report about the program they read.

import string

# Reports an error at a position of the source, which `source_location`
# returns. Only programs that run in the interpreter can use it, as generators
# do.
ext fun error_at(StringLiteral location, String message)
ext fun error_at(StringLiteral location, StringLiteral message)
