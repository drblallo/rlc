# The colors and the sizes of an interface. `ui.scene` imports this.

# ---- colors

# The colors with a name.
enum Palette:
    none
    red
    green
    blue
    yellow
    orange
    purple
    black
    white
    gray

# A color by its red, green and blue, from 0 to 255.
cls Rgb:
    Int r
    Int g
    Int b

# A color, where `Palette::none` is that of the theme.
using Color = Palette | Rgb

# ---- sizes

# a size, or the size of the theme
enum Inherit:
    theme

# A size, or `Inherit::theme` for that of the theme.
using Size = Inherit | Int

# the thickness of a text, or that of the theme
enum Weight:
    theme
    regular
    bold

# Sizes and font for the widgets of a part of the scene. Backends that draw
# pictures read the sizes as pixels, backends that draw characters ignore
# them. What is left out is that of the theme, as in
# Sizes{cell: 22, gap: 0}. face is a font file, read from where the pictures
# are, as "fonts/map.ttf", or the names of fonts of the computer, as
# "Georgia, serif", of which the first there is taken. color is that of the
# texts.
cls Sizes:
    Size cell
    Size font
    Size gap
    StringLiteral face
    Weight weight
    Color color

# ---- themes

# The colors and the sizes of a scene, which is a `Theme`.
trait<T> SceneTheme:
    fun is_scene_theme(T theme)

# The colors of the whole interface: behind it, of its texts, of buttons and
# cells, and of the marks of a widget that a click can act on, that a right
# click can, under the mouse, and selected. What is left out is that of the
# theme.
cls Colors:
    Color background
    Color text
    Color button
    Color active
    Color secondary
    Color hover
    Color selected

# The colors of a game, as `to_theme` gives them.
cls<Colors C> Theme:
    Bool unused

fun<Colors C> is_scene_theme(Theme<C> theme):
    return

# The theme of a game, by its type:
#
#     map to_theme:
#         Game -> Theme<Colors{background: black, text: white}>
map to_theme -> SceneTheme:
    for<T> T -> Theme<Colors{}>
