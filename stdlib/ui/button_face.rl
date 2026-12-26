# What the buttons made from actions show. `ui.scene` imports this.

import ui.drawable

# What a rule of `button_face` gives: a widget, or an `ActionTitle`.
trait<T> ButtonFace:
    fun is_button_face(T face)

fun<Drawable K> is_button_face(K face):
    return

# What the button of an action shows instead of its title. The kind shows the
# action, so that Field<"card", ...> shows the argument the button stands
# for.
#
#     map button_face:
#         GameWait -> Caption<"Stay in the harbor">
#         GamePlay -> Field<"card", PictureOf<"cards/{}.png", 120, 190>>
cls ActionTitle:
    Bool unused

fun is_button_face(ActionTitle face):
    return

# What the buttons of each action show.
map button_face -> ButtonFace:
    for<T> T -> ActionTitle
