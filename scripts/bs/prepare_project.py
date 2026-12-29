"""Install the shared 5v5 scene without replacing Studio's local device binding."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def prepare_project(directory, *, check=False):
    template = json.loads((directory / "project.template.json").read_text(encoding="utf-8"))
    path = directory / "project.json"
    try:
        project = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        project = {}
    if not isinstance(project, dict) or project.get("version", 1) not in (1, template["version"]):
        raise ValueError(f"Unsupported Booster Studio project format in {path}")
    if project.get("agentDevTarget") is not None and not isinstance(project["agentDevTarget"], dict):
        raise ValueError(f"Invalid agentDevTarget in {path}")
    if check or all(project.get(key) == value for key, value in template.items()):
        return
    project.pop("sceneId", None)  # Studio v1 used a flat scene ID.
    project.update(template)
    with NamedTemporaryFile(mode="w", dir=directory, encoding="utf-8", delete=False) as output:
        json.dump(project, output, ensure_ascii=False)
        output.write("\n")
    Path(output.name).replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate the local project format without writing files")
    args = parser.parse_args()
    try:
        prepare_project(Path(__file__).resolve().parents[2] / ".booster-studio", check=args.check)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot prepare Booster Studio project.json - {error}") from error
