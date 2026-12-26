"""Shows the pages that rlc-doc writes for the standard library.

The pages are plain markdown, which can be read without this. Here
declarations are told apart by their kind and kept together with their
description, and the types in code are linked to where they are described.
custom.css has the looks.
"""

import html
import re

from docutils import nodes

KINDS = ("cls", "trait", "enum", "using", "map", "act")


def is_page(docname):
    return docname.startswith("stdlib/") and not docname.endswith("index")


def is_declaration(node):
    # examples are rl instead
    return isinstance(node, nodes.literal_block) and node.get("language") == "rlc"


def declaration_of(section):
    """What follows the title of a section, if it is a declaration."""
    for node in section:
        # docutils leaves a message when another title has the same name
        if isinstance(node, (nodes.title, nodes.target, nodes.system_message)):
            continue
        return node.astext() if is_declaration(node) else ""
    return ""


def kind_of(section):
    """The keyword of the type that a section describes, if it is about one."""
    for line in declaration_of(section).splitlines():
        if not line.startswith(("@", "#")):
            keyword = re.match(r"\w*", line).group()
            return keyword if keyword in KINDS else None
    return None


def mark_page(app, doctree):
    if not is_page(app.env.docname):
        return
    for section in list(doctree.findall(nodes.section)):
        kind = kind_of(section)
        if kind is not None:
            section["classes"] += ["rl-type", "rl-" + kind]
            continue
        # a function and the text that describes it are one entry
        children = section.children
        section.children = []
        entry = None
        for child in children:
            if isinstance(child, (nodes.section, nodes.title)):
                entry = None
            elif is_declaration(child):
                is_import = child.astext().startswith("import ")
                entry = None if is_import else nodes.container(classes=["rl-entry"])
                if entry is not None:
                    section += entry
            if entry is not None:
                entry += child
            else:
                section += child


def collect_types(app, env):
    env.rlc_types = {}
    for docname in filter(is_page, env.found_docs):
        for section in env.get_doctree(docname).findall(nodes.section):
            if "rl-type" not in section["classes"]:
                continue
            name = section[0].astext()
            if "rl-act" in section["classes"]:
                # the type of an action is not named as the action
                found = re.search(r"->\s*(\w+)", declaration_of(section))
                name = found.group(1) if found else name
            env.rlc_types[name] = (docname, section["ids"][0])
    return []


def link_types(app, pagename, templatename, context, doctree):
    if not is_page(pagename) or "body" not in context:
        return
    types = app.env.rlc_types

    def link_block(block):
        text = html.unescape(re.sub(r"<[^>]*>", "", block.group()))
        # what the declaration names is not a type of the library
        own = set()
        for parameters, name in re.findall(
            r"^\s*(?:ext )?\w+(?:<(.*?)>)?\s+(\w+)", text, re.MULTILINE
        ):
            own.add(name)
            own.update(re.findall(r"(\w+)(?:\.\.\.)?\s*(?:,|$)", parameters))

        def link(match):
            name = match.group(1)
            if name in own or name not in types:
                return match.group()
            docname, anchor = types[name]
            page = "" if docname == pagename else app.builder.get_relative_uri(
                pagename, docname
            )
            return f'<a href="{page}#{anchor}">{match.group()}</a>'

        return re.sub(r'<span class="nc">(\w+)</span>', link, block.group())

    context["body"] = re.sub(
        r"<pre>.*?</pre>", link_block, context["body"], flags=re.DOTALL
    )


def setup(app):
    app.connect("doctree-read", mark_page)
    app.connect("env-updated", collect_types)
    app.connect("html-page-context", link_types)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
