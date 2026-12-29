"""Record the GC palette and optionally annotate a two-team K1 training match."""

import os


COLORS = ("blue", "red", "yellow", "black", "white", "green", "orange", "purple", "brown", "gray")


def training_jerseys(text):
    if not text:
        return {}
    result = {}
    try:
        entries = text.lower().split(",")
        if len(entries) != 2:
            raise ValueError
        for entry in entries:
            team, field, keeper = entry.strip().split(":")
            number = int(team)
            if number not in range(1, 256) or number in result:
                raise ValueError
            result[number] = COLORS.index(field), COLORS.index(keeper)
        first, second = result.values()
        if set(first).intersection(second):
            raise ValueError
    except ValueError:
        raise ValueError("SOCCER_K1_JERSEYS must specify two distinct team:field:keeper "
                         "entries with no shared colors, e.g. 29:blue:blue,31:red:red") from None
    return result


def _describe(colors):
    def name(index):
        return COLORS[index] if index in range(len(COLORS)) else f"unknown({index})"
    return ",".join(f"{team}:{name(field)}:{name(keeper)}" for team, (field, keeper) in colors.items())


class JerseyPalette:
    def __init__(self, logger, training=""):
        self.logger = logger
        self.training = training_jerseys(training)
        self.previous = None

    def annotate(self, packet):
        teams = packet["teams"]
        raw = {t["teamNumber"]: (t["fieldPlayerColour"], t["goalkeeperColour"]) for t in teams}
        use_training = self.training and self.training.keys() == raw.keys()
        if use_training:
            # Preserve the wire values. Both the visual classifier and strategy
            # consume the same supplement, independent of packet team order.
            for team in teams:
                field, keeper = self.training[team["teamNumber"]]
                team["trainingJerseys"] = dict(fieldPlayerColour=field, goalkeeperColour=keeper)

        source = packet["sourceIp"]
        if self.previous == (source, raw):
            return
        self.previous = source, raw
        msg = f"[jerseys] source={source} gc={_describe(raw)}"
        if use_training:
            self.logger.warning(f"{msg} training={_describe(self.training)}")
        elif self.training:
            self.logger.warning(f"{msg} ignoring SOCCER_K1_JERSEYS: team numbers do not match")
        else:
            self.logger.info(msg)


if __name__ == "__main__":
    try:
        training_jerseys(os.environ.get("SOCCER_K1_JERSEYS"))
    except ValueError as exc:
        raise SystemExit(str(exc))
