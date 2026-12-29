"""Run on each K1 *before* replacing its source configuration."""

from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

from src.framework.config import PlayerInfo, local_profile
from src.framework.perception.localization.localization.field_dimensions import FIELD_PRESETS

LOCAL = Path("config/local/camera.json")
CONFIG = Path("src/framework/perception/k1_reference_vision/config/vision.yaml")


def camera_offsets(path):
    data = (
        json.loads(path.read_text())
        if path.suffix == ".json"
        else yaml.safe_load(path.read_bytes())["camera"]
    )
    keys = ("pitch_compensation", "yaw_compensation")
    if (
        not isinstance(data, dict)
        or (path.suffix == ".json" and set(data) != set(keys))
        or any(type(data.get(k)) not in (int, float) or not math.isfinite(data[k]) for k in keys)
    ):
        raise ValueError(f"Expected finite pitch and yaw in {path}")
    return {k: data[k] for k in keys}


def capture(root: Path, player: PlayerInfo):
    directory = root / "config/local"
    identity = directory / "player.json"
    offsets = root / LOCAL
    configured, controller = local_profile(root)
    if identity.exists():
        player = configured
    if (
        type(player.player_id) is not int
        or not 1 <= player.player_id <= 5
        or type(player.team_id) is not int
        or not 1 <= player.team_id <= 255
    ):
        raise ValueError("Check PlayerInfo before saving the K1 profile")
    sizes = ", ".join(f"{name} {field.length:g} x {field.width:g} m" for name, field in FIELD_PRESETS.items())
    values = [
        (identity, dict(team_id=player.team_id, player_id=player.player_id,
                        _field_type_comment=f"Pitch length x width: {sizes}.",
                        field_type=player.field_type, game_controller_ip=controller)),
        (offsets, camera_offsets(offsets if offsets.exists() else root / CONFIG)),
    ]
    directory.mkdir(parents=True, exist_ok=True)
    for path, data in values:
        if path.exists():
            print(f"Kept {path}: {data}")
            continue
        with path.open("x") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")
        print(f"Saved {path}: {data}")


if __name__ == "__main__":
    capture(Path(__file__).resolve().parents[3], PlayerInfo())
