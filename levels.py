"""Original layouts. Coordinates are (column, row), with origin at top left."""
# . floor, space void, # wall, ! hazard, S spawn, E exit,
# B/G dye station, b/g matching gate, X timed gate.
LEVELS = {
    "navigation_train_a": ("S... ", "   . ", " !..E"),
    "navigation_train_b": ("S.   ", " ... ", "   . ", " !.E "),
    "navigation_dev":     ("  ..E", "  .  ", "S..  ", " !.  "),
    "navigation_test":    ("S.   ", " ..! ", "  .  ", "  ..E"),
    "color_train_a":      (" .B. ", "S..bE", " .#. "),
    "color_train_b":      ("S...X ", " .# . ", " ..GgE", "   .. "),
        "color_train_turn_n": (
        "   B  ",
        "S...bE",
        "      ",
    ),

    "color_train_turn_s": (
        "S...  ",
        "   .bE",
        "   B  ",
    ),

    "color_train_turn_e": (
        "S.    ",
        " ...B ",
        "  .   ",
        "  bE  ",
    ),

    "color_train_turn_w": (
        "    .S",
        " B... ",
        "   .  ",
        "  Eb  ",
    ),
    "color_dev":          (" ..G ", "S.#gE", " ... "),
    "color_dev_replan": ("S..X.B", "  .   ", "  ..bE", "   B  "),
    "color_test":         (" ..B. ", "S.X#bE", " ...! "),
}

SPLITS = {
    split: tuple(name for name in LEVELS if name.split("_")[1] == split)
    for split in ("train", "dev", "test")
}
