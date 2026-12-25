# Writes the start of a game as a saved object of Tabletop Simulator: tiles
# that lie on each other in the order in which the scene of the game draws
# them, with no script. tabletop(game) returns the text of the file, and
# ui/tts_entry.rl is the program that rlc --interpret runs to write it:
#
#     rlc game_ui.rl stdlib/ui/tts_entry.rl -i stdlib --interpret=emit_ui -o game.json
#
# The format is described in
# https://kb.tabletopsimulator.com/custom-content/save-file-format.
#
# The elements of a Placed, a PlacedAt or a Scatter are pieces that players
# move, a DeckOf is a deck, and a BagOf is a bag. The rest is the board, which
# is locked. What only takes clicks, as buttons, is left out.
#
# The scene is walked once. Each kind appends its items from the pixel (0, 0)
# and returns how large it is, and what holds it moves them to their place.

import ui.bindings
import ui.values

# ---- sizes in Tabletop Simulator
#
# How large its objects are when they are not scaled, in its units, which are
# about an inch. Its documentation does not tell them, so these are estimates.

const TABLETOP_TILE_SIDE = 2.0
const TABLETOP_CARD_HEIGHT = 3.0
const TABLETOP_BLOCK_SIDE = 1.0
const TABLETOP_CHECKER_SIDE = 1.0
# the height of a line of text of size 64
const TABLETOP_TEXT_HEIGHT = 1.0
# where the board lies, over the table, and how thick the tiles are
const TABLETOP_GROUND = 1.0
const TABLETOP_THICKNESS = 0.1

# ---- what lies on the table

enum TabletopShape:
    picture
    block
    round
    text
    lines
    deck
    bag

    fun equal(TabletopShape other) -> Bool:
        return self.value == other.value

cls TabletopPixel:
    Int x
    Int y

# A thing in a rectangle of pixels. The items a deck or a bag contains, as many
# as inside, come after it.
cls TabletopItem:
    TabletopShape shape
    Int x
    Int y
    Int w
    Int h
    Rgb color
    # the file of a picture, or of the back of a deck
    String file
    # what a text says, or the name of a piece
    String text
    # the corners of lines, from the top left corner of the rectangle
    Vector<TabletopPixel> corners
    Int stroke
    # whether players move it
    Bool piece
    # the number of the piece among those without a place, or 0
    Int waiting
    Int inside

# how large something is, and which items it has made
cls TabletopBox:
    Bool shown
    Int w
    Int h
    Int start
    Int end

cls TabletopStyle:
    Int cell
    Int font
    Int gap
    Int padding
    Rgb text
    Rgb background
    Rgb shade
    Rgb active

cls<G> TabletopMaker:
    G game
    Vector<TabletopItem> items
    # the positions in the enclosing collections, outermost first
    Vector<Int> indices
    TabletopStyle style
    # who looks: -1 for what everyone sees, -2 for everything
    Int viewer
    Int waiting

fun tabletop_rgb(Int r, Int g, Int b) -> Rgb:
    let color : Rgb
    color.r = r
    color.g = g
    color.b = b
    return color

fun tabletop_color(Color color, Rgb otherwise) -> Rgb:
    if color is Rgb:
        return color
    if color is Palette:
        # the same as in pygame, in the order of Palette
        let reds = [0, 255, 0, 0, 255, 255, 160, 0, 255, 190]
        let greens = [0, 0, 255, 0, 255, 165, 32, 0, 255, 190]
        let blues = [0, 0, 0, 255, 0, 0, 240, 0, 255, 190]
        let i = as_int(color)
        if i != 0:
            return tabletop_rgb(reds[i], greens[i], blues[i])
    return otherwise

fun is_no_color(Color color) -> Bool:
    if color is Palette:
        return as_int(color) == 0
    return false

fun tabletop_size(Size size, Int otherwise) -> Int:
    if size is Int:
        return size
    return otherwise

# ---- reading values

trait<T> TabletopNumber:
    fun tabletop_number(T value) -> Int

fun tabletop_number(Int value) -> Int:
    return value

fun tabletop_number(Bool value) -> Int:
    return int(value)

fun<Int A, Int B> tabletop_number(BInt<A, B> value) -> Int:
    return value.value

fun<Int A, Int B> tabletop_number(LinearlyDistributedInt<A, B> value) -> Int:
    return value.value

fun<Enum T> tabletop_number(T value) -> Int:
    return as_int(value)

fun<T> number_in(T value) -> Int:
    if value is TabletopNumber:
        return tabletop_number(value)
    return 0

# the number in the field called wanted
fun<T> number_field(T value, StringLiteral wanted) -> Int:
    for name, member of value:
        if s(name) == s(wanted):
            return number_in(member)
    return 0

fun<T> tabletop_text(T value) -> String:
    if value is String:
        return value + ""s
    if value is EnumMembers:
        return s(as_string_literal(value))
    else:
        if value is TabletopNumber:
            if value is Bool:
                return to_string(value)
            return to_string(tabletop_number(value))
        else:
            return to_string(value)

# the elements of what a collection shows
trait<E, V> TabletopList:
    fun tabletop_elements(V value, Vector<E> out)

fun<T, Int N> tabletop_elements(T[N] value, Vector<T> out):
    let i = 0
    while i < N:
        out.append(value[i])
        i = i + 1

fun<T> tabletop_elements(Vector<T> value, Vector<T> out):
    let i = 0
    while i < value.size():
        out.append(value.get(i))
        i = i + 1

fun<T, Int N> tabletop_elements(BoundedVector<T, N> value, Vector<T> out):
    let i = 0
    while i < value.size():
        out.append(value.get(i))
        i = i + 1

# ---- calling the functions of the scene

cls<Function F> TabletopFunction:
    Bool unused

fun takes_ints(type F, type G, Int count) -> Bool:
    return arity_after_game(F, G) == count

# result = given, for templates, which do not know that they have one type
fun<R, S> keep(R result, S given):
    if given is R:
        result = given

# Whether F has a result about value, or about the game if it takes that.
fun<G, V, Function F> can_ask(TabletopMaker<G> maker, TabletopFunction<F> function, V value) -> Bool:
    if asks_about(F, V):
        if asks_viewer(F):
            return can F(value, maker.viewer)
        else:
            return can F(value)
    else:
        if asks_viewer(F):
            return can F(maker.game, maker.viewer)
        else:
            return can F(maker.game)

fun<G, V, R, Function F> ask(TabletopMaker<G> maker, TabletopFunction<F> function, V value, R result):
    if asks_about(F, V):
        if asks_viewer(F):
            keep(result, F(value, maker.viewer))
        else:
            keep(result, F(value))
    else:
        if asks_viewer(F):
            keep(result, F(maker.game, maker.viewer))
        else:
            keep(result, F(maker.game))

# Whether F has a result for the game and the first of numbers, of which it
# takes at most four.
fun<G, Function F> can_ask_at(TabletopMaker<G> maker, TabletopFunction<F> function, Vector<Int> numbers) -> Bool:
    if takes_ints(F, G, 1):
        return can F(maker.game, numbers.get(0))
    else:
        if takes_ints(F, G, 2):
            return can F(maker.game, numbers.get(0), numbers.get(1))
        else:
            if takes_ints(F, G, 3):
                return can F(maker.game, numbers.get(0), numbers.get(1), numbers.get(2))
            else:
                if takes_ints(F, G, 4):
                    return can F(maker.game, numbers.get(0), numbers.get(1), numbers.get(2), numbers.get(3))
    return false

fun<G, R, Function F> ask_at(TabletopMaker<G> maker, TabletopFunction<F> function, Vector<Int> numbers, R result):
    if takes_ints(F, G, 1):
        keep(result, F(maker.game, numbers.get(0)))
    else:
        if takes_ints(F, G, 2):
            keep(result, F(maker.game, numbers.get(0), numbers.get(1)))
        else:
            if takes_ints(F, G, 3):
                keep(result, F(maker.game, numbers.get(0), numbers.get(1), numbers.get(2)))
            else:
                if takes_ints(F, G, 4):
                    keep(result, F(maker.game, numbers.get(0), numbers.get(1), numbers.get(2), numbers.get(3)))

# ---- walking the scene

# the kinds that show their value alone
trait<G, V, K> TabletopLeaf:
    fun tabletop_leaf(TabletopMaker<G> maker, K kind, V value) -> TabletopBox

# the kinds that show others
trait<G, V, C, K> TabletopLayout:
    fun tabletop_layout(TabletopMaker<G> maker, K kind, V value, C path) -> TabletopBox

fun shown_box(Int w, Int h) -> TabletopBox:
    let box : TabletopBox
    box.shown = true
    box.w = w
    box.h = h
    return box

# the items of value shown as kind says, or none for a kind that is not here
fun<G, K, V, C> box_of(TabletopMaker<G> maker, K kind, V value, C path) -> TabletopBox:
    let box : TabletopBox
    let start = maker.items.size()
    if kind is TabletopLayout<G, V, C>:
        box = tabletop_layout(maker, kind, value, path)
    else:
        if kind is TabletopLeaf<G, V>:
            box = tabletop_leaf(maker, kind, value)
    if !box.shown:
        maker.items.resize(start)
    box.start = start
    box.end = maker.items.size()
    return box

fun<G, V, C, P> value_box(TabletopMaker<G> maker, V value, Cursor<C, P> path) -> TabletopBox:
    let kind : to_scene(C)
    return box_of(maker, kind, value, path)

# value shown by the kind that is given in kind, or by that of its type
fun<G, K, V, C, P> element_box(TabletopMaker<G> maker, K kind, V value, Cursor<C, P> path) -> TabletopBox:
    for name, child of kind:
        if !(child is UIIndex) and !(child is StackAtPoint) and !(child is EveryIndex):
            return box_of(maker, child, value, path)
    return value_box(maker, value, path)

fun<G> move_box(TabletopMaker<G> maker, TabletopBox box, Int x, Int y):
    let i = box.start
    while i < box.end:
        ref item = maker.items.get(i)
        item.x = item.x + x
        item.y = item.y + y
        i = i + 1

fun<G> add_item(TabletopMaker<G> maker, TabletopShape shape, Int w, Int h, Rgb color):
    let item : TabletopItem
    item.shape = shape
    item.w = w
    item.h = h
    item.color = color
    maker.items.append(item)

# ---- values

# The size of a text is an estimate, as only the program that draws it has
# the font.
fun<G> text_size(TabletopMaker<G> maker, String text) -> TabletopPixel:
    let size : TabletopPixel
    let i = 0
    let line = 0
    let lines = 1
    while i < text.size():
        line = line + 1
        if text.get(i) == '\n':
            lines = lines + 1
            line = 0
        size.x = max(size.x, line * maker.style.font * 2 / 5)
        i = i + 1
    size.y = lines * maker.style.font * 7 / 10
    return size

fun<G> text_box(TabletopMaker<G> maker, String text) -> TabletopBox:
    let size = text_size(maker, text)
    if text.size() != 0:
        add_item(maker, TabletopShape::text, size.x, size.y, maker.style.text)
        maker.items.back().text = text
    return shown_box(size.x, size.y)

# A method is only known by its name, which cannot be called here, so a label
# with one is left out.
fun<G, V, Text T> tabletop_leaf(TabletopMaker<G> maker, Label<T> kind, V value) -> TabletopBox:
    if length(T.method) != 0:
        let nothing : TabletopBox
        return nothing
    return text_box(maker, s(T.prefix) + tabletop_text(value) + s(T.suffix))

fun<G, V, Int Width> tabletop_leaf(TabletopMaker<G> maker, Paragraph<Width> kind, V value) -> TabletopBox:
    let text = tabletop_text(value)
    let across = max(1, Width * 5 / 2 / maker.style.font)
    let line = 0
    let space = -1
    let i = 0
    while i < text.size():
        if text.get(i) == '\n':
            line = i + 1
            space = -1
        if text.get(i) == ' ':
            space = i
        if i - line >= across and space != -1:
            text.get(space) = '\n'
            line = space + 1
            space = -1
        i = i + 1
    return text_box(maker, text)

fun<G, V> tabletop_leaf(TabletopMaker<G> maker, EnumLabel kind, V value) -> TabletopBox:
    return text_box(maker, tabletop_text(value))

fun<G, V, StringLiteral Title> tabletop_leaf(TabletopMaker<G> maker, Caption<Title> kind, V value) -> TabletopBox:
    return text_box(maker, s(Title))

fun<G, V, Int Count, Face[Count] Faces> tabletop_leaf(TabletopMaker<G> maker, Cell<Count, Faces> kind, V value) -> TabletopBox:
    let side = maker.style.cell
    let i = number_in(value) - first_face(value)
    let faces = Faces
    add_item(maker, TabletopShape::block, side, side, tabletop_color(faces[i].color, maker.style.shade))
    let text = text_box(maker, s(faces[i].text))
    text.start = maker.items.size() - int(length(faces[i].text) != 0)
    text.end = maker.items.size()
    move_box(maker, text, (side - text.w) / 2, (side - text.h) / 2)
    return shown_box(side, side)

# A circle that is drawn with a line is one when it is on the board, and a
# round piece when players move it.
fun<G> circle_box(TabletopMaker<G> maker, Int radius, Circle circle) -> TabletopBox:
    let shape = TabletopShape::round
    if circle.width != 0:
        shape = TabletopShape::lines
    add_item(maker, shape, 2 * radius, 2 * radius, tabletop_color(circle.color, maker.style.active))
    if circle.width != 0:
        ref item = maker.items.back()
        item.stroke = circle.width
        # the corners of a shape with 16 sides, in thousandths of the radius
        let cosines = [1000, 924, 707, 383, 0, -383, -707, -924, -1000, -924, -707, -383, 0, 383, 707, 924]
        let i = 0
        while i < 16:
            let corner : TabletopPixel
            corner.x = radius + radius * cosines[i] / 1000
            corner.y = radius + radius * cosines[(i + 12) % 16] / 1000
            item.corners.append(corner)
            i = i + 1
    return shown_box(2 * radius, 2 * radius)

fun<G, V, Circle C> tabletop_leaf(TabletopMaker<G> maker, Ring<C> kind, V value) -> TabletopBox:
    return circle_box(maker, C.radius, C)

fun<G, V, Rectangle R> tabletop_leaf(TabletopMaker<G> maker, Filled<R> kind, V value) -> TabletopBox:
    add_item(maker, TabletopShape::block, R.width, R.height, tabletop_color(R.color, maker.style.shade))
    return shown_box(R.width, R.height)

fun<G> picture_box(TabletopMaker<G> maker, String file, Int w, Int h) -> TabletopBox:
    add_item(maker, TabletopShape::picture, w, h, tabletop_rgb(255, 255, 255))
    maker.items.back().file = file
    return shown_box(w, h)

fun<G, V, StringLiteral File, Int Width, Int Height> tabletop_leaf(TabletopMaker<G> maker, Picture<File, Width, Height> kind, V value) -> TabletopBox:
    return picture_box(maker, s(File), Width, Height)

fun<G, V, StringLiteral Pattern, Int Width, Int Height> tabletop_leaf(TabletopMaker<G> maker, PictureOf<Pattern, Width, Height> kind, V value) -> TabletopBox:
    let pattern = s(Pattern)
    let file = ""s
    let i = 0
    while i < pattern.size():
        if pattern.substring_matches("{}", i):
            file.append(tabletop_text(value))
            i = i + 1
        else:
            file.append(pattern.get(i))
        i = i + 1
    return picture_box(maker, file, Width, Height)

fun<G, V, Function F, Stroke S> tabletop_leaf(TabletopMaker<G> maker, Polygon<F, S> kind, V value) -> TabletopBox:
    let function : TabletopFunction<F>
    if !can_ask(maker, function, value):
        let nothing : TabletopBox
        return nothing
    let corners : function_result(F)
    ask(maker, function, value, corners)
    add_corners(maker, corners, tabletop_color(S.color, maker.style.active), S.width)
    return shown_box(0, 0)

fun<G, V> add_corners(TabletopMaker<G> maker, V corners, Rgb color, Int stroke):
    let points : Vector<scene_element(V)>
    read_elements(corners, points)
    if points.size() < 3:
        return
    add_item(maker, TabletopShape::lines, 0, 0, color)
    ref item = maker.items.back()
    item.stroke = max(1, stroke)
    for point in points:
        let corner : TabletopPixel
        corner.x = number_field(point, "x")
        corner.y = number_field(point, "y")
        item.corners.append(corner)

# ---- parts of the value

fun<G, V, C, P, StringLiteral Name, Kinds...> tabletop_layout(TabletopMaker<G> maker, Field<Name, Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let paths : paths_type(C)
    for name, member, inner of value, paths:
        if s(name) == s(Name):
            return element_box(maker, kind, member, at_field(path, inner))
    let nothing : TabletopBox
    return nothing

# a name before a field
fun<G, V, C, P> named_box(TabletopMaker<G> maker, StringLiteral name, V member, Cursor<C, P> path) -> TabletopBox:
    let start = maker.items.size()
    let boxes : Vector<TabletopBox>
    let caption = text_box(maker, s(name))
    caption.start = start
    caption.end = maker.items.size()
    boxes.append(caption)
    boxes.append(value_box(maker, member, path))
    if !boxes.get(1).shown:
        let nothing : TabletopBox
        return nothing
    let box = arranged(maker, boxes, false)
    box.start = start
    box.end = maker.items.size()
    return box

fun<G, V, C, P, Kinds...> tabletop_layout(TabletopMaker<G> maker, Fields<Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let boxes : Vector<TabletopBox>
    let paths : paths_type(C)
    for name, member, inner of value, paths:
        if !is_internal(name):
            boxes.append(named_box(maker, name, member, at_field(path, inner)))
    return arranged(maker, boxes, true)

fun<G, V, C, P, Int Count, StringLiteral[Count] Names> tabletop_layout(TabletopMaker<G> maker, NamedFields<Count, Names> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let boxes : Vector<TabletopBox>
    let paths : paths_type(C)
    let i = 0
    while i < Count:
        for name, member, inner of value, paths:
            if s(name) == s(Names[i]):
                boxes.append(named_box(maker, name, member, at_field(path, inner)))
        i = i + 1
    return arranged(maker, boxes, true)

# ---- showing part of the time

fun<G, V, C, P, Function F, K, Otherwise...> tabletop_layout(TabletopMaker<G> maker, When<F, K, Otherwise...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let function : TabletopFunction<F>
    let holds = can_ask(maker, function, value)
    if holds:
        let answer : function_result(F)
        ask(maker, function, value, answer)
        holds = number_in(answer) != 0
    return chosen_box(maker, kind, value, path, int(!holds))

fun<G, V, C, P, K, Otherwise...> tabletop_layout(TabletopMaker<G> maker, OwnerOnly<K, Otherwise...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let owner = number_field(value, "owner")
    let sees = owner == -1 or maker.viewer == -2 or maker.viewer == owner
    return chosen_box(maker, kind, value, path, int(!sees))

# the child of kind at position chosen, or nothing
fun<G, K, V, C> chosen_box(TabletopMaker<G> maker, K kind, V value, C path, Int chosen) -> TabletopBox:
    let i = 0
    for name, child of kind:
        if i == chosen:
            return box_of(maker, child, value, path)
        i = i + 1
    let nothing : TabletopBox
    return nothing

fun<G, V, C, P, Function F, K> tabletop_layout(TabletopMaker<G> maker, Computed<F, K> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let function : TabletopFunction<F>
    if !can_ask(maker, function, value):
        let nothing : TabletopBox
        return nothing
    let detached : Cursor<Path<function_result(F)>, P>
    let result : function_result(F)
    ask(maker, function, value, result)
    return box_of(maker, kind.child, result, detached)

fun<G, V, C, P, Function F, Circle Shape, K> tabletop_layout(TabletopMaker<G> maker, Disc<F, Shape, K> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let function : TabletopFunction<F>
    if !can_ask(maker, function, value):
        let nothing : TabletopBox
        return nothing
    let answer : function_result(F)
    ask(maker, function, value, answer)
    let radius = number_in(answer)
    let box = circle_box(maker, radius, Shape)
    let inside = box_of(maker, kind.child, value, path)
    move_box(maker, inside, radius - inside.w / 2, radius - inside.h / 2)
    return box

# ---- layouts

# Puts boxes one after the other, down or to the right. There is nothing when
# none of them is shown.
fun<G> arranged(TabletopMaker<G> maker, Vector<TabletopBox> boxes, Bool down) -> TabletopBox:
    let main = 0
    let cross = 0
    let shown = boxes.size() == 0
    for box in boxes:
        if box.shown:
            if shown:
                main = main + maker.style.gap
            shown = true
            if down:
                move_box(maker, box, 0, main)
                main = main + box.h
                cross = max(cross, box.w)
            else:
                move_box(maker, box, main, 0)
                main = main + box.w
                cross = max(cross, box.h)
    let result = shown_box(main, cross)
    if down:
        result = shown_box(cross, main)
    result.shown = shown
    return result

fun<G, K, V, C> boxes_of(TabletopMaker<G> maker, K kind, V value, C path) -> Vector<TabletopBox>:
    let boxes : Vector<TabletopBox>
    for name, child of kind:
        boxes.append(box_of(maker, child, value, path))
    return boxes

fun<G, V, C, P, Kinds...> tabletop_layout(TabletopMaker<G> maker, Column<Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    return arranged(maker, boxes_of(maker, kind, value, path), true)

fun<G, V, C, P, Kinds...> tabletop_layout(TabletopMaker<G> maker, Row<Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    return arranged(maker, boxes_of(maker, kind, value, path), false)

fun<G, V, C, P, Kinds...> tabletop_layout(TabletopMaker<G> maker, Layers<Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let boxes = boxes_of(maker, kind, value, path)
    let result = largest(boxes)
    result.shown = result.shown or boxes.size() == 0
    return result

# as large as the largest of boxes, and shown when one of them is
fun largest(Vector<TabletopBox> boxes) -> TabletopBox:
    let result : TabletopBox
    for box in boxes:
        if box.shown:
            result.shown = true
            result.w = max(result.w, box.w)
            result.h = max(result.h, box.h)
    return result

# the kinds whose elements continue on the next line of a Wrap
trait<G, V, C, K> TabletopFlow:
    fun flow_boxes(TabletopMaker<G> maker, K kind, V value, C path) -> Vector<TabletopBox>

fun<G, V, C, P, Kinds...> flow_boxes(TabletopMaker<G> maker, List<Kinds...> kind, V value, Cursor<C, P> path) -> Vector<TabletopBox>:
    return collection_boxes(maker, kind, value, path)

fun<G, V, C, P, Int Width, Kinds...> tabletop_layout(TabletopMaker<G> maker, Wrap<Width, Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let boxes : Vector<TabletopBox>
    for name, child of kind:
        if child is TabletopFlow<G, V, Cursor<C, P>>:
            for box in flow_boxes(maker, child, value, path):
                boxes.append(box)
        else:
            boxes.append(box_of(maker, child, value, path))
    let result : TabletopBox
    let x = 0
    let y = 0
    let height = 0
    for box in boxes:
        if box.shown:
            result.shown = true
            if x != 0 and x + box.w > Width:
                x = 0
                y = y + height + maker.style.gap
                height = 0
            move_box(maker, box, x, y)
            result.w = max(result.w, x + box.w)
            height = max(height, box.h)
            x = x + box.w + maker.style.gap
    result.h = y + height
    return result

fun<G, V, C, P, StringLiteral Title, K> tabletop_layout(TabletopMaker<G> maker, Titled<Title, K> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let row : Row<Caption<Title>, K>
    return box_of(maker, row, value, path)

# A child centered in a rectangle that is padding pixels larger, or at its
# corner.
fun<G> framed(TabletopMaker<G> maker, TabletopBox child, Int width, Int height, Int padding, Bool centered) -> TabletopBox:
    let result = shown_box(max(width, child.w + 2 * padding), max(height, child.h + 2 * padding))
    result.shown = child.shown
    if centered:
        move_box(maker, child, (result.w - child.w) / 2, (result.h - child.h) / 2)
    else:
        move_box(maker, child, padding, padding)
    return result

# what is behind a child is made first, before its size is known
fun<G> resize_item(TabletopMaker<G> maker, Int i, TabletopBox box):
    maker.items.get(i).w = box.w
    maker.items.get(i).h = box.h

fun<G, V, C, P, K> tabletop_layout(TabletopMaker<G> maker, Framed<K> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let behind = maker.items.size()
    add_item(maker, TabletopShape::block, 0, 0, maker.style.shade)
    let child = box_of(maker, kind.child, value, path)
    let result = framed(maker, child, 0, 0, maker.style.padding, true)
    resize_item(maker, behind, result)
    return result

fun<G, V, C, P, Area A, K> tabletop_layout(TabletopMaker<G> maker, Boxed<A, K> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let area = A
    let behind = maker.items.size()
    if !is_no_color(area.color):
        add_item(maker, TabletopShape::block, 0, 0, tabletop_color(area.color, maker.style.shade))
    if !is_no_color(area.border):
        add_item(maker, TabletopShape::lines, 0, 0, tabletop_color(area.border, maker.style.text))
    let end = maker.items.size()
    let child = box_of(maker, kind.child, value, path)
    let result = framed(maker, child, area.width, area.height, area.padding, area.centered)
    let i = behind
    while i < end:
        resize_item(maker, i, result)
        if maker.items.get(i).shape == TabletopShape::lines:
            maker.items.get(i).stroke = 1
            maker.items.get(i).corners = rectangle_corners(result.w, result.h)
        i = i + 1
    return result

fun rectangle_corners(Int w, Int h) -> Vector<TabletopPixel>:
    let corners : Vector<TabletopPixel>
    let i = 0
    while i < 4:
        let corner : TabletopPixel
        if i == 1 or i == 2:
            corner.x = w
        if i >= 2:
            corner.y = h
        corners.append(corner)
        i = i + 1
    return corners

fun<G, V, C, P, Sizes S, K> tabletop_layout(TabletopMaker<G> maker, Style<S, K> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let sizes = S
    let before = maker.style
    maker.style.cell = tabletop_size(sizes.cell, before.cell)
    maker.style.font = tabletop_size(sizes.font, before.font)
    maker.style.gap = tabletop_size(sizes.gap, before.gap)
    maker.style.text = tabletop_color(sizes.color, before.text)
    let result = box_of(maker, kind.child, value, path)
    maker.style = before
    return result

fun<G, V, C, P, K> tabletop_layout(TabletopMaker<G> maker, Unmarked<K> kind, V value, Cursor<C, P> path) -> TabletopBox:
    return box_of(maker, kind.child, value, path)

fun<G, V, C, P, K, Handlers...> tabletop_layout(TabletopMaker<G> maker, WithEvents<K, Handlers...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    return box_of(maker, kind.child, value, path)

# ---- collections

fun<V, E> read_elements(V value, Vector<E> out):
    if value is TabletopList<E>:
        tabletop_elements(value, out)

# a box for each element of value, also for those that are not shown
fun<G, K, V, C, P> collection_boxes(TabletopMaker<G> maker, K kind, V value, Cursor<C, P> path) -> Vector<TabletopBox>:
    let boxes : Vector<TabletopBox>
    let inner : Cursor<indexed_path(C), P>
    let elements : Vector<scene_element(V)>
    read_elements(value, elements)
    let i = 0
    while i < elements.size():
        maker.indices.append(i)
        boxes.append(element_box(maker, kind, elements.get(i), inner))
        maker.indices.drop_back(1)
        i = i + 1
    return boxes

fun<G, V, C, P, Kinds...> tabletop_layout(TabletopMaker<G> maker, List<Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    return arranged(maker, collection_boxes(maker, kind, value, path), true)

fun<G, V, C, P, Int Columns, Kinds...> tabletop_layout(TabletopMaker<G> maker, Grid<Columns, Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let boxes = collection_boxes(maker, kind, value, path)
    let cell = largest(boxes)
    let gap = maker.style.gap
    let i = 0
    while i < boxes.size():
        if boxes.get(i).shown:
            move_box(maker, boxes.get(i), i % Columns * (cell.w + gap), i / Columns * (cell.h + gap))
        i = i + 1
    let rows = (boxes.size() + Columns - 1) / Columns
    let result = shown_box(max(0, Columns * (cell.w + gap) - gap), max(0, rows * (cell.h + gap) - gap))
    result.shown = cell.shown or boxes.size() == 0
    return result

fun<G, C, P, T, Int Columns, Int Rows> tabletop_layout(TabletopMaker<G> maker, Grid2D kind, T[Columns][Rows] value, Cursor<C, P> path) -> TabletopBox:
    return box_of(maker, matrix_layout(value), value, path)

# ---- pieces

# Makes the items of box one that players move. What lies on the lowest one
# follows it. A text would not, so it becomes the name of the piece, and a line
# is only kept, as something solid, when there is nothing else.
fun<G> make_piece(TabletopMaker<G> maker, TabletopBox box):
    let kept : Vector<TabletopItem>
    let words = ""s
    let line = -1
    let i = box.start
    while i < box.end:
        ref item = maker.items.get(i)
        if item.shape == TabletopShape::text:
            if words.size() != 0:
                words.append(" ")
            words.append(item.text)
        else:
            if item.shape == TabletopShape::lines:
                if line == -1:
                    line = i
            else:
                kept.append(item)
        i = i + 1
    if kept.size() == 0:
        let item : TabletopItem
        item.shape = TabletopShape::block
        item.w = box.w
        item.h = box.h
        item.color = maker.style.shade
        if line != -1:
            item = maker.items.get(line)
            item.shape = TabletopShape::round
        if item.w != 0 and item.h != 0:
            kept.append(item)
    maker.items.resize(box.start)
    i = 0
    while i < kept.size():
        ref item = kept.get(i)
        item.piece = true
        if i == 0 and item.text.size() == 0:
            item.text = words
        maker.items.append(item)
        i = i + 1
    box.end = maker.items.size()

# The elements of value as pieces, centered at the pixels of points. Those that
# are not in placed wait beside the board.
fun<G, K, V, C, P> placed_pieces(TabletopMaker<G> maker, K kind, V value, Cursor<C, P> path, Vector<TabletopPixel> points, Vector<Bool> placed, Bool stack):
    let inner : Cursor<indexed_path(C), P>
    let elements : Vector<scene_element(V)>
    read_elements(value, elements)
    let boxes : Vector<TabletopBox>
    let i = 0
    while i < elements.size():
        maker.indices.append(i)
        let box = element_box(maker, kind, elements.get(i), inner)
        maker.indices.drop_back(1)
        if box.shown:
            make_piece(maker, box)
        if !placed.get(i):
            maker.waiting = maker.waiting + 1
            let j = box.start
            while j < box.end:
                maker.items.get(j).waiting = maker.waiting
                j = j + 1
            box.shown = false
        boxes.append(box)
        i = i + 1
    i = 0
    while i < boxes.size():
        if boxes.get(i).shown:
            # those at the same pixel are side by side, unless they stack
            let before = 0
            let width = 0
            let j = 0
            while j < boxes.size():
                if boxes.get(j).shown and points.get(j).x == points.get(i).x and points.get(j).y == points.get(i).y:
                    if j < i:
                        before = before + boxes.get(j).w + maker.style.gap
                    width = width + boxes.get(j).w + maker.style.gap
                j = j + 1
            if stack:
                before = 0
                width = boxes.get(i).w + maker.style.gap
            let x = points.get(i).x - (width - maker.style.gap) / 2 + before
            move_box(maker, boxes.get(i), x, points.get(i).y - boxes.get(i).h / 2)
        i = i + 1

# what the functions of a Placed take after the game, the viewer last
fun<G> position_numbers(TabletopMaker<G> maker, Int i, Bool every) -> Vector<Int>:
    let numbers : Vector<Int>
    if every:
        for index in maker.indices:
            numbers.append(index)
    numbers.append(i)
    numbers.append(maker.viewer)
    return numbers

fun<G, V, C, P, Function X, Function Y, Kinds...> tabletop_layout(TabletopMaker<G> maker, Placed<X, Y, Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let across : TabletopFunction<X>
    let down : TabletopFunction<Y>
    let stack = false
    let every = false
    for name, child of kind:
        stack = stack or child is StackAtPoint
        every = every or child is EveryIndex
    let points : Vector<TabletopPixel>
    let placed : Vector<Bool>
    let elements : Vector<scene_element(V)>
    read_elements(value, elements)
    while points.size() < elements.size():
        let numbers = position_numbers(maker, points.size(), every)
        let point : TabletopPixel
        let holds = can_ask_at(maker, across, numbers) and can_ask_at(maker, down, numbers)
        if holds:
            let x : function_result(X)
            let y : function_result(Y)
            ask_at(maker, across, numbers, x)
            ask_at(maker, down, numbers, y)
            point.x = number_in(x)
            point.y = number_in(y)
        points.append(point)
        placed.append(holds)
    placed_pieces(maker, kind, value, path, points, placed, stack)
    return shown_box(0, 0)

fun<G, V, C, P, Function F, Kinds...> tabletop_layout(TabletopMaker<G> maker, PlacedAt<F, Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let position : TabletopFunction<F>
    let stack = false
    let every = false
    for name, child of kind:
        stack = stack or child is StackAtPoint
        every = every or child is EveryIndex
    let points : Vector<TabletopPixel>
    let placed : Vector<Bool>
    let elements : Vector<scene_element(V)>
    read_elements(value, elements)
    while points.size() < elements.size():
        let numbers = position_numbers(maker, points.size(), every)
        let point : TabletopPixel
        let holds = can_ask_at(maker, position, numbers)
        if holds:
            let pixel : function_result(F)
            ask_at(maker, position, numbers, pixel)
            point.x = number_field(pixel, "x")
            point.y = number_field(pixel, "y")
        points.append(point)
        placed.append(holds)
    placed_pieces(maker, kind, value, path, points, placed, stack)
    return shown_box(0, 0)

fun<G, V, C, P, StringLiteral X, StringLiteral Y, Kinds...> tabletop_layout(TabletopMaker<G> maker, Scatter<X, Y, Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    let points : Vector<TabletopPixel>
    let placed : Vector<Bool>
    let elements : Vector<scene_element(V)>
    read_elements(value, elements)
    for element in elements:
        let point : TabletopPixel
        point.x = number_field(element, X) * (maker.style.cell + maker.style.gap) + maker.style.cell / 2
        point.y = number_field(element, Y) * (maker.style.cell + maker.style.gap) + maker.style.cell / 2
        points.append(point)
        placed.append(true)
    placed_pieces(maker, kind, value, path, points, placed, true)
    return shown_box(0, 0)

# The elements of value in a deck, or in a bag called title. Who opens it sees
# all of them. A card must have a picture on both sides, so elements without
# one are put in a bag too.
fun<G, K, V, C, P> pile_box(TabletopMaker<G> maker, K kind, V value, Cursor<C, P> path, StringLiteral back, StringLiteral title, Bool cards) -> TabletopBox:
    let pile = maker.items.size()
    add_item(maker, TabletopShape::bag, 0, 0, tabletop_rgb(115, 76, 51))
    let viewer = maker.viewer
    maker.viewer = -2
    let boxes = collection_boxes(maker, kind, value, path)
    maker.viewer = viewer
    let made = maker.items
    maker.items.resize(pile + 1)
    let pictures = cards and length(back) != 0
    for box in boxes:
        if box.shown:
            let part : TabletopMaker<Int>
            part.style = maker.style
            let i = box.start
            while i < box.end:
                part.items.append(made.get(i))
                i = i + 1
            box.start = 0
            box.end = part.items.size()
            make_piece(part, box)
            # one object for each element: its picture, or what is at the bottom
            let chosen = -1
            i = 0
            while i < part.items.size():
                ref item = part.items.get(i)
                if item.inside == 0 and (chosen == -1 or item.shape == TabletopShape::picture):
                    chosen = i
                i = i + 1
            if chosen != -1:
                let item = part.items.get(chosen)
                item.text = part.items.get(0).text
                item.x = 0
                item.y = 0
                pictures = pictures and item.shape == TabletopShape::picture
                maker.items.append(item)
    let result = largest(boxes)
    ref item = maker.items.get(pile)
    item.inside = maker.items.size() - pile - 1
    item.piece = true
    item.text = s(title)
    result.shown = item.inside != 0
    if pictures:
        item.shape = TabletopShape::deck
        # a color would be that of its cards
        item.color = tabletop_rgb(255, 255, 255)
        item.file = s(back)
    item.w = result.w
    item.h = result.h
    return result

fun<G, V, C, P, StringLiteral Back, Kinds...> tabletop_layout(TabletopMaker<G> maker, DeckOf<Back, Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    return pile_box(maker, kind, value, path, Back, "", true)

fun<G, V, C, P, StringLiteral Title, Kinds...> tabletop_layout(TabletopMaker<G> maker, BagOf<Title, Kinds...> kind, V value, Cursor<C, P> path) -> TabletopBox:
    return pile_box(maker, kind, value, path, "", Title, false)

# ---- the file

trait<K> TabletopSetting:
    fun tabletop_setting(K setting, String pictures, Int width)

fun<StringLiteral Pictures, Int Width> tabletop_setting(Tabletop<Pictures, Width> setting, String pictures, Int width):
    pictures = s(Pictures)
    width = Width

fun<K> use_setting(K setting, String pictures, Int width):
    if setting is TabletopSetting:
        tabletop_setting(setting, pictures, width)

trait<K> TabletopTheme:
    fun tabletop_colors(K theme, TabletopStyle style)

fun<Colors C> tabletop_colors(Theme<C> theme, TabletopStyle style):
    let colors = C
    style.background = tabletop_color(colors.background, style.background)
    style.text = tabletop_color(colors.text, style.text)
    style.shade = tabletop_color(colors.button, style.shade)
    style.active = tabletop_color(colors.active, style.active)

fun<K> use_theme(K theme, TabletopStyle style):
    if theme is TabletopTheme:
        tabletop_colors(theme, style)

# Where the pictures are when the game does not tell: next to the file that
# location, as of source_location, is in. Empty when only a part of its path is
# known.
fun pictures_beside(StringLiteral location) -> String:
    let path = s(location)
    let end = 0
    let i = 0
    while i < path.size():
        if path.get(i) == '\\':
            path.get(i) = '/'
        if path.get(i) == '/':
            end = i + 1
        i = i + 1
    let address = "file://"s
    if path.size() > 1 and path.get(1) == ':':
        address.append("/")
    else:
        if path.size() == 0 or path.get(0) != '/':
            return ""s
    path.drop_back(path.size() - end)
    address.append(path)
    return address

cls TabletopWriter:
    String out
    String pictures
    Float unit
    # the pixel at the center of the table
    Int x
    Int y
    Int count

# Everything is written once, at the end of out, because a program that is
# interpreted takes long to copy texts.
fun json_name(String out, StringLiteral name):
    out.append('"')
    out.append(name)
    out.append("\":")

fun json_field(String out, StringLiteral name, String value):
    json_name(out, name)
    out.append(value)
    out.append(',')

fun json_field(String out, StringLiteral name, Float value):
    json_name(out, name)
    append_to_string(value, out)
    out.append(',')

fun json_field(String out, StringLiteral name, Int value):
    json_name(out, name)
    append_to_string(value, out)
    out.append(',')

fun json_field(String out, StringLiteral name, Bool value):
    json_name(out, name)
    append_to_string(value, out)
    out.append(',')

fun json_field(String out, StringLiteral name, Rgb color):
    json_name(out, name)
    out.append('{')
    json_field(out, "r", float(color.r) / 255.0)
    json_field(out, "g", float(color.g) / 255.0)
    json_field(out, "b", float(color.b) / 255.0)
    json_close(out, "},")

# closes the object or the list that out ends with, whose last part has a comma
fun json_close(String out, StringLiteral end):
    if out.back() == ',':
        out.drop_back(1)
    out.append(end)

fun hexadecimal(Int number) -> String:
    let digits = "0123456789abcdef"s
    let out = ""s
    let scale = 1048576
    while scale != 0:
        out.append(digits.get(number / scale % 16))
        scale = scale / 16
    return out

fun picture_address(TabletopWriter writer, String file) -> String:
    let address = writer.pictures
    let i = 0
    while i < file.size():
        if file.get(i) == ' ':
            address.append("%20")
        else:
            address.append(file.get(i))
        i = i + 1
    return quoted(address)

fun write_transform(TabletopWriter writer, TabletopItem item, Float height, Float x, Float y, Float z):
    ref out = writer.out
    out.append("\"Transform\":{")
    json_field(out, "posX", float(2 * (item.x - writer.x) + item.w) / 2.0 * writer.unit)
    json_field(out, "posY", height)
    json_field(out, "posZ", 0.0 - float(2 * (item.y - writer.y) + item.h) / 2.0 * writer.unit)
    # what is upright for who sits at the bottom of the board: a text lies on
    # its back, and a deck lies face down
    if item.shape == TabletopShape::text:
        json_field(out, "rotX", 90)
    else:
        json_field(out, "rotY", 180)
    if item.shape == TabletopShape::deck:
        json_field(out, "rotZ", 180)
    json_field(out, "scaleX", x)
    json_field(out, "scaleY", y)
    json_field(out, "scaleZ", z)
    json_close(out, "},")

# the picture of a card, as a sheet with one card, with the number of the sheet
fun card_sheet(TabletopWriter writer, Int number, String face, String back):
    ref out = writer.out
    out.append('"')
    append_to_string(number, out)
    out.append("\":{")
    json_field(out, "FaceURL", picture_address(writer, face))
    json_field(out, "BackURL", picture_address(writer, back))
    out.append("\"NumWidth\":1,\"NumHeight\":1,\"BackIsHidden\":true},")

# the fields of every object that are not what the program takes for granted
fun begin_object(TabletopWriter writer, StringLiteral name, TabletopItem item, String nickname):
    writer.count = writer.count + 1
    ref out = writer.out
    out.append("{\"Name\":\"")
    out.append(name)
    out.append("\",")
    if nickname.size() != 0:
        json_field(out, "Nickname", quoted(nickname))
    json_field(out, "GUID", quoted(hexadecimal(writer.count)))
    json_field(out, "ColorDiffuse", item.color)
    json_field(out, "Locked", !item.piece)
    json_field(out, "Grid", false)

# the object for items.get(i), which is not in a deck, and for what it contains
fun write_object(TabletopWriter writer, Vector<TabletopItem> items, Int i, Float height):
    ref item = items.get(i)
    let w = float(item.w) * writer.unit
    let h = float(item.h) * writer.unit
    if item.shape == TabletopShape::picture:
        begin_object(writer, "Custom_Tile", item, item.text)
        write_transform(writer, item, height, w / TABLETOP_TILE_SIDE, 1.0, h / TABLETOP_TILE_SIDE)
        let address = picture_address(writer, item.file)
        writer.out.append("\"CustomImage\":{")
        json_field(writer.out, "ImageURL", address)
        json_field(writer.out, "ImageSecondaryURL", address)
        # a box, whose sides do not depend on the shape of the picture
        writer.out.append("\"WidthScale\":0,\"CustomTile\":{\"Type\":0,")
        json_field(writer.out, "Thickness", TABLETOP_THICKNESS)
        json_field(writer.out, "Stackable", false)
        json_field(writer.out, "Stretch", true)
        json_close(writer.out, "}},")
    if item.shape == TabletopShape::block:
        begin_object(writer, "BlockSquare", item, item.text)
        write_transform(writer, item, height, w / TABLETOP_BLOCK_SIDE, TABLETOP_THICKNESS / TABLETOP_BLOCK_SIDE, h / TABLETOP_BLOCK_SIDE)
    if item.shape == TabletopShape::round:
        begin_object(writer, "Checker_white", item, item.text)
        write_transform(writer, item, height, w / TABLETOP_CHECKER_SIDE, w / TABLETOP_CHECKER_SIDE, h / TABLETOP_CHECKER_SIDE)
    if item.shape == TabletopShape::text:
        begin_object(writer, "3DText", item, ""s)
        # the size of a line, as the text gives how many there are
        let lines = 1 + item.text.count('\n')
        let scale = h / float(lines) / TABLETOP_TEXT_HEIGHT
        write_transform(writer, item, height, scale, scale, scale)
        writer.out.append("\"Text\":{")
        json_field(writer.out, "Text", quoted(item.text))
        json_field(writer.out, "colorstate", item.color)
        json_field(writer.out, "fontSize", 64)
        json_close(writer.out, "},")
    if item.shape == TabletopShape::bag:
        begin_object(writer, "Bag", item, item.text)
        # it falls on the table, as it is higher than a tile
        write_transform(writer, item, height + 1.0, 1.0, 1.0, 1.0)
        writer.out.append("\"ContainedObjects\":[")
        let j = i + 1
        while j <= i + item.inside:
            items.get(j).x = item.x
            items.get(j).y = item.y
            write_object(writer, items, j, height + 1.0)
            j = j + 1
        json_close(writer.out, "],")
    if item.shape == TabletopShape::deck:
        write_deck(writer, items, i, height)
    json_close(writer.out, "},")

# Each picture is a sheet with one card. The number of a card is that of its
# sheet and two digits for its place there. A deck cannot have a single card.
fun write_deck(TabletopWriter writer, Vector<TabletopItem> items, Int i, Float height):
    let item = items.get(i)
    let scale = float(item.h) * writer.unit / TABLETOP_CARD_HEIGHT
    let sheets : Vector<String>
    let numbers : Vector<Int>
    let j = i + 1
    while j <= i + item.inside:
        ref card = items.get(j)
        let sheet = 0
        while sheet < sheets.size() and !(sheets.get(sheet) == card.file):
            sheet = sheet + 1
        if sheet == sheets.size():
            sheets.append(card.file)
        numbers.append(sheet + 1)
        j = j + 1
    let single = numbers.size() == 1
    if !single:
        begin_object(writer, "DeckCustom", item, item.text)
        write_transform(writer, item, height + 1.0, scale, 1.0, scale)
        json_field(writer.out, "HideWhenFaceDown", true)
        writer.out.append("\"DeckIDs\":[")
        for number in numbers:
            append_to_string(number * 100, writer.out)
            writer.out.append(',')
        json_close(writer.out, "],\"CustomDeck\":{")
        j = 0
        while j < sheets.size():
            card_sheet(writer, j + 1, sheets.get(j), item.file)
            j = j + 1
        json_close(writer.out, "},")
        writer.out.append("\"ContainedObjects\":[")
    j = 0
    while j < numbers.size():
        let card = item
        card.text = items.get(i + 1 + j).text
        begin_object(writer, "CardCustom", card, card.text)
        write_transform(writer, card, height, scale, 1.0, scale)
        json_field(writer.out, "HideWhenFaceDown", true)
        json_field(writer.out, "Hands", true)
        json_field(writer.out, "CardID", numbers.get(j) * 100)
        writer.out.append("\"CustomDeck\":{")
        card_sheet(writer, numbers.get(j), sheets.get(numbers.get(j) - 1), item.file)
        json_close(writer.out, "},")
        if !single:
            json_close(writer.out, "},")
        j = j + 1
    if !single:
        json_close(writer.out, "],")

# Puts what has no place in columns at the right of the board, which is w by h
# pixels.
fun place_waiting(Vector<TabletopItem> items, Int w, Int h, Int gap):
    let x = w + 2 * gap
    let y = 0
    let widest = 0
    let i = 0
    while i < items.size():
        let waiting = items.get(i).waiting
        if waiting == 0:
            i = i + 1 + items.get(i).inside
        else:
            # the items of one piece follow each other
            let start = i
            let left = items.get(i).x
            let top = items.get(i).y
            let right = left
            let bottom = top
            while i < items.size() and items.get(i).waiting == waiting:
                ref item = items.get(i)
                left = min(left, item.x)
                top = min(top, item.y)
                right = max(right, item.x + item.w)
                bottom = max(bottom, item.y + item.h)
                i = i + 1
            if y != 0 and y + bottom - top > h:
                x = x + widest + gap
                y = 0
                widest = 0
            while start < i:
                items.get(start).x = items.get(start).x - left + x
                items.get(start).y = items.get(start).y - top + y
                start = start + 1
            y = y + bottom - top + gap
            widest = max(widest, right - left)

# What others can lie on, in horizontal bands of the board, so that an item is
# compared only with those near it.
cls TabletopSolid:
    Int left
    Int top
    Int right
    Int bottom
    # how many are under it
    Int level

cls TabletopStack:
    Vector<TabletopSolid>[64] bands
    # the height of a band
    Int pitch

    fun band_of(Int y) -> Int:
        return max(0, min(63, y / self.pitch))

    # how many are under item, which is added to them if it is solid
    fun level_of(TabletopItem item, Bool solid) -> Int:
        let part : TabletopSolid
        part.left = item.x
        part.top = item.y
        part.right = item.x + item.w
        part.bottom = item.y + item.h
        let first = self.band_of(part.top)
        let last = self.band_of(part.bottom)
        let i = first
        while i <= last:
            for other in self.bands[i]:
                if other.level >= part.level and other.left < part.right and part.left < other.right and other.top < part.bottom and part.top < other.bottom:
                    part.level = other.level + 1
            i = i + 1
        i = first
        while solid and i <= last:
            self.bands[i].append(part)
            i = i + 1
        return part.level

fun<G> tabletop(G game) -> String:
    let maker : TabletopMaker<G>
    maker.game = game
    maker.viewer = -1
    maker.style.cell = 64
    maker.style.font = 28
    maker.style.gap = 6
    maker.style.padding = 8
    maker.style.text = tabletop_rgb(20, 20, 20)
    maker.style.background = tabletop_rgb(250, 250, 250)
    maker.style.shade = tabletop_rgb(220, 220, 220)
    maker.style.active = tabletop_rgb(0, 125, 96)
    let theme : to_theme(G)
    use_theme(theme, maker.style)
    let path : Cursor<Path<G>, Events<>>
    # the board is under everything
    add_item(maker, TabletopShape::block, 0, 0, maker.style.background)
    let box = value_box(maker, game, path)
    let margin = maker.style.padding
    move_box(maker, box, margin, margin)
    let w = box.w + 2 * margin
    let h = box.h + 2 * margin
    resize_item(maker, 0, shown_box(w, h))
    place_waiting(maker.items, w, h, margin)

    let writer : TabletopWriter
    let setting : to_tabletop(G)
    let width = 20
    use_setting(setting, writer.pictures, width)
    if writer.pictures.size() == 0:
        writer.pictures = pictures_beside(source_location(to_scene(G)))
        if writer.pictures.size() == 0:
            for item in maker.items:
                if item.file.size() != 0:
                    error_at(source_location(to_scene(G)), "Tabletop Simulator needs the address of the pictures. Give rlc the whole path of this file, or add map to_tabletop: "s + s(type_name(G)) + " -> Tabletop<\"https://...\", 20>"s)
    writer.unit = float(width) / float(max(w, h))
    writer.x = w / 2
    writer.y = h / 2
    write_table(writer, maker.items, h)
    return writer.out

# the corners of a line, from the center of the table
fun write_line(TabletopWriter writer, TabletopItem item, Float height):
    ref out = writer.out
    out.append("{\"points3\":[")
    for corner in item.corners:
        out.append('{')
        json_field(out, "x", float(item.x + corner.x - writer.x) * writer.unit)
        json_field(out, "y", height)
        json_field(out, "z", 0.0 - float(item.y + corner.y - writer.y) * writer.unit)
        json_close(out, "},")
    json_close(out, "],")
    json_field(out, "color", item.color)
    json_field(out, "thickness", float(item.stroke) * writer.unit)
    json_field(out, "loop", true)
    json_close(out, "},")

# the whole file, for a board that is h pixels high
fun write_table(TabletopWriter writer, Vector<TabletopItem> items, Int h):
    writer.out.append('{')
    let empty = ["SaveName", "GameMode", "Date", "Table", "Sky", "Note", "Rules", "LuaScript", "LuaScriptState", "XmlUI"]
    let i = 0
    while i < 10:
        json_field(writer.out, empty[i], "\"\""s)
        i = i + 1
    writer.out.append("\"ObjectStates\":[")
    let stack : TabletopStack
    stack.pitch = h / 64 + 1
    let heights : Vector<Float>
    i = 0
    while i < items.size():
        ref item = items.get(i)
        let solid = !(item.shape == TabletopShape::text) and !(item.shape == TabletopShape::lines) and item.w != 0
        # a little space, so that nothing starts inside of what is under it
        let height = TABLETOP_GROUND + float(stack.level_of(item, solid)) * TABLETOP_THICKNESS * 1.1
        if item.shape == TabletopShape::lines:
            heights.append(height)
        else:
            writer.out.append('\n')
            write_object(writer, items, i, height)
        i = i + 1 + item.inside
    json_close(writer.out, "\n],\"VectorLines\":[")
    let line = 0
    i = 0
    while i < items.size():
        ref item = items.get(i)
        if item.shape == TabletopShape::lines:
            write_line(writer, item, heights.get(line))
            line = line + 1
        i = i + 1 + item.inside
    json_close(writer.out, "]}\n")
