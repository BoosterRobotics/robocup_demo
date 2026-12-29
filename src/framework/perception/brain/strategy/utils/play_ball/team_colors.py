"""Match K1 shirt labels to the current GameController assignment."""

Shirt_unknown = 0
Shirt_own = 1
Shirt_opponent = 2

_COLORS = {name: i for i, name in enumerate((
    "blue", "red", "yellow", "black", "white", "green", "orange", "purple", "brown", "gray",
))}
COLOR_NAMES = tuple(_COLORS)  # Canonical names in GameController order, before aliases.
_COLORS.update(cyan=0, magenta=1, pink=1, grey=9)


def studio_shirt_colors(own, other):
    """Map Studio sides to field colors, ignoring overlapping keeper colors."""
    if own and other:
        a, b = own[0], other[0]
        if a != b and a in range(len(COLOR_NAMES)) and b in range(len(COLOR_NAMES)):
            return (a,), (b,)
    # Relative labels are valid even before the first referee packet.
    return (0,), (1,)


def shirt(color, own, other):
    color_id = _COLORS.get(color)
    if color_id is None:
        return Shirt_unknown
    ours = color_id in own
    if ours == (color_id in other):
        return Shirt_unknown
    return Shirt_own if ours else Shirt_opponent


def keeper_shirt(color, team):
    """Only a distinct goalkeeper color gives role evidence, never a player ID."""
    if len(team) != 2 or team[0] == team[1]:
        return None
    color_id = _COLORS.get(color)
    return color_id == team[1] if color_id in team else None
