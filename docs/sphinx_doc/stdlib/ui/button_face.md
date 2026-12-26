# ui.button_face

What the buttons made from actions show. `ui.scene` imports this.

```rlc
import ui.button_face
```

It also imports [`ui.drawable`](../ui/drawable.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/button_face.rl)

## ButtonFace

```rlc
trait<T> ButtonFace:
    fun is_button_face(T face)
```

What a rule of `button_face` gives: a widget, or an `ActionTitle`.

**Satisfied by:** [`ActionButtons`](../ui/drawable.md#actionbuttons), [`ActionSpots`](../ui/drawable.md#actionspots), [`ActionSpotsAt`](../ui/drawable.md#actionspotsat), [`ActionTitle`](#actiontitle), [`Animation`](../ui/drawable.md#animation), [`Boxed`](../ui/drawable.md#boxed), [`Button`](../ui/drawable.md#button), [`Caption`](../ui/drawable.md#caption), [`Cell`](../ui/drawable.md#cell), [`Column`](../ui/drawable.md#column), [`Computed`](../ui/drawable.md#computed), [`ComputedFor`](../ui/drawable.md#computedfor), [`Delayed`](../ui/drawable.md#delayed), [`Disc`](../ui/drawable.md#disc), [`EnumLabel`](../ui/drawable.md#enumlabel), [`Expands`](../ui/drawable.md#expands), [`Field`](../ui/drawable.md#field), [`Fields`](../ui/drawable.md#fields), [`Filled`](../ui/drawable.md#filled), [`Follows`](../ui/drawable.md#follows), [`Framed`](../ui/drawable.md#framed), [`Grid`](../ui/drawable.md#grid), [`Grid2D`](../ui/drawable.md#grid2d), [`Label`](../ui/drawable.md#label), [`Lasts`](../ui/drawable.md#lasts), [`Layers`](../ui/drawable.md#layers), [`LegalButtons`](../ui/drawable.md#legalbuttons), [`List`](../ui/drawable.md#list), [`NamedFields`](../ui/drawable.md#namedfields), [`OwnerOnly`](../ui/drawable.md#owneronly), [`Paragraph`](../ui/drawable.md#paragraph), [`Picture`](../ui/drawable.md#picture), [`PictureOf`](../ui/drawable.md#pictureof), [`Placed`](../ui/drawable.md#placed), [`PlacedAt`](../ui/drawable.md#placedat), [`Polygon`](../ui/drawable.md#polygon), [`Ring`](../ui/drawable.md#ring), [`Rises`](../ui/drawable.md#rises), [`Row`](../ui/drawable.md#row), [`Scatter`](../ui/drawable.md#scatter), [`Style`](../ui/drawable.md#style), [`Titled`](../ui/drawable.md#titled), [`Tooltip`](../ui/drawable.md#tooltip), [`Travels`](../ui/drawable.md#travels), [`Unmarked`](../ui/drawable.md#unmarked), [`Unseen`](../ui/drawable.md#unseen), [`When`](../ui/drawable.md#when), [`WithEvents`](../ui/drawable.md#withevents), [`Wrap`](../ui/drawable.md#wrap).

## ActionTitle

```rlc
cls ActionTitle
```

What the button of an action shows instead of its title. The kind shows the
action, so that Field\<"card", ...> shows the argument the button stands
for.

```rl
map button_face:
    GameWait -> Caption<"Stay in the harbor">
    GamePlay -> Field<"card", PictureOf<"cards/{}.png", 120, 190>>
```

**Satisfies:** [`ButtonFace`](#buttonface).

## button_face

```rlc
map button_face -> ButtonFace:
    for<T> T -> ActionTitle
```

What the buttons of each action show.
