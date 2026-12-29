"""Save K1 compensation angles to the vision configs, local profile and sample directory."""

import json
import math
import stat
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from ..k1.robot_profile import CONFIG, LOCAL, camera_offsets

INSTALLED = Path("install/k1_reference_vision/share/k1_reference_vision/config/vision.yaml")


def installed_config(root):
    path = root / INSTALLED
    if not path.exists():
        merged = root / "install/share/k1_reference_vision/config/vision.yaml"
        if merged.is_file():
            path = merged
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run ./scripts/build_real.sh --ros-only first.")
    if path.is_symlink() and path.resolve() != (root / CONFIG).resolve():
        raise ValueError(f"Unexpected installed configuration link: {path}")
    return path


def _field(mapping, name):
    if isinstance(mapping, yaml.MappingNode):
        values = [v for k, v in mapping.value if k.value == name]
        if len(values) == 1:
            return values[0]
    raise ValueError(f"Expected exactly one '{name}' field in the YAML file")


def _replace_angles(original, angles):
    # Preserve comments, models, formatting and line endings.
    text = original.decode("utf-8")
    camera = _field(yaml.compose(text, Loader=yaml.SafeLoader), "camera")
    edits = []
    for key, angle in angles.items():
        node = _field(camera, key)
        if (
            not isinstance(node, yaml.ScalarNode)
            or node.style in ("|", ">")
            or node.start_mark.index < camera.start_mark.index
            or not math.isfinite(angle)
        ):
            raise ValueError(f"Invalid value for camera.{key}")
        edits.append((node.start_mark.index, node.end_mark.index, f"{angle:.4f}"))
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    expected = yaml.safe_load(original)
    expected["camera"].update({k: float(f"{v:.4f}") for k, v in angles.items()})
    if yaml.safe_load(text) != expected:
        raise ValueError("Update cancelled because it would change other settings")
    return text.encode("utf-8")


def _stage(stack, path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        stack.callback(tmp.unlink, missing_ok=True)
        f.write(data)
    if path.exists():
        tmp.chmod(stat.S_IMODE(path.stat().st_mode))
    return tmp


def update_config(root, pitch, yaw, *, sample_dir):
    source = root / CONFIG
    installed = installed_config(root)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Expected a regular file: {source}")
    angles = {"pitch_compensation": pitch, "yaw_compensation": yaw}
    # Patch each copy separately: installation-specific settings may differ.
    paths = [source] if installed.resolve() == source.resolve() else [source, installed]
    with ExitStack() as stack:
        pending = []
        for path in paths:
            original = path.read_bytes()
            updated = _replace_angles(original, angles)
            if updated != original:
                pending.append((path, _stage(stack, path, updated), _stage(stack, path, original)))
        local = root / LOCAL
        if local.is_symlink():
            raise ValueError(f"Unexpected camera override link: {local}")
        if local.exists():
            camera_offsets(local)
        archive = sample_dir / "camera.json"
        if archive.is_symlink() or archive.exists():
            raise FileExistsError(f"Calibration result already exists: {archive}")
        local.parent.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(angles, indent=2, allow_nan=False) + "\n").encode()
        for path in (local, archive):
            backup = _stage(stack, path, path.read_bytes()) if path.exists() else None
            pending.append((path, _stage(stack, path, data), backup))
        # Stage all outputs first; on failure restore old files and remove new ones.
        with ExitStack() as rollback:
            for path, staged, backup in pending:
                staged.replace(path)
                if backup is None:
                    rollback.callback(path.unlink, missing_ok=True)
                else:
                    rollback.callback(backup.replace, path)
            rollback.pop_all()


def sync_vision_config(root):
    """Explicit full-file refresh for manual vision.yaml edits."""
    source = root / CONFIG
    installed = installed_config(root)
    data = source.read_bytes()
    local = root / LOCAL
    if local.exists():
        data = _replace_angles(data, camera_offsets(local))
        if installed.is_symlink() and data != source.read_bytes():
            raise ValueError("Local angle override requires a regular installed vision.yaml")
    document = yaml.safe_load(data)
    if not isinstance(document, dict) or not isinstance(document.get("camera"), dict):
        raise ValueError(f"Missing camera settings in {source}")
    if installed.read_bytes() != data:
        with ExitStack() as stack:
            _stage(stack, installed, data).replace(installed)
        print(f"Updated {installed}. Restart vision to apply.")
    else:
        print("Installed vision.yaml is current.")


def confirm_update(root, pitch, yaw, *, sample_dir):
    print("\nSave these compensation angles to the following files?")
    print(f"  {CONFIG}\n  {installed_config(root).relative_to(root)}")
    print(f"  {LOCAL}\n  {sample_dir / 'camera.json'}")
    while True:
        try:
            answer = input("[y/Y] Save  [n/N] Skip  [q/Q] Quit: ").strip().lower()
        except EOFError:
            print("\nNo confirmation received. Configuration unchanged.")
            return
        if answer == "y":
            try:
                update_config(root, pitch, yaw, sample_dir=sample_dir)
            except yaml.YAMLError as exc:
                raise ValueError(f"Failed to parse the configuration: {exc}") from exc
            print(f"Vision configs and {LOCAL} updated. Backup: {sample_dir / 'camera.json'}")
            print("Restart vision to apply. No rebuild needed.")
            return
        if answer in ("n", "q"):
            print("Configuration unchanged." if answer == "n" else "Exiting without saving.")
            return
        print("Enter y, n, or q (case-insensitive).")
