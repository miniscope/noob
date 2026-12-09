"""
Stamp a JS package's `package.json` for publishing to npm, from a release tag
such as `js-core-v0.1.0`.

In the tree every JS package is at version 0.0.0, and depends on the other
workspace packages as `"*"` so npm always links the workspace copy. This writes
the release version into the package's `package.json`, and pins each workspace
dependency to `^` the newest release of that package reachable from HEAD. It
edits `package.json` in place, so it's meant for a CI checkout.

Reports the package's directory name, npm name and tag prefix as `key=value`
lines, appended to `--outputs` (`$GITHUB_OUTPUT` in a workflow) or printed.
"""

import argparse
import json
import sys
from pathlib import Path

from changelog import REPO_ROOT, released_version, tag_prefix


def workspaces() -> dict[str, Path]:
    """The directory of each package in the root `package.json`'s workspaces, by npm name."""
    root = json.loads((REPO_ROOT / "package.json").read_text())
    directories = [d for pattern in root["workspaces"] for d in sorted(REPO_ROOT.glob(pattern))]
    return {json.loads((d / "package.json").read_text())["name"]: d for d in directories}


def from_tag(tag: str, packages: dict[str, Path]) -> tuple[Path, str]:
    """The package a release tag belongs to, and the version it releases."""
    for directory in packages.values():
        prefix = tag_prefix(directory.name)
        if tag.startswith(prefix):
            return directory, tag.removeprefix(prefix)
    sys.exit(f"{tag} is not a release tag of any JS package")


def stamp(directory: Path, version: str, packages: dict[str, Path]) -> dict:
    """Write the version and pinned workspace dependencies into a package's `package.json`."""
    if not version[:1].isdigit():
        sys.exit(f"{version!r} is not a version")
    path = directory / "package.json"
    manifest = json.loads(path.read_text())
    manifest["version"] = version

    dependencies = manifest.get("dependencies", {})
    for name in dependencies.keys() & packages.keys():
        dependencies[name] = f"^{released_version(packages[name].name)}"

    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="the release tag to stamp from, e.g. js-core-v0.1.0")
    parser.add_argument(
        "--outputs", type=Path, help="file to append the outputs to, e.g. $GITHUB_OUTPUT"
    )
    args = parser.parse_args()

    packages = workspaces()
    directory, version = from_tag(args.tag, packages)
    manifest = stamp(directory, version, packages)
    print(json.dumps({k: manifest.get(k) for k in ("name", "version", "dependencies")}, indent=2))

    outputs = (
        f"package={directory.name}\n"
        f"name={manifest['name']}\n"
        f"tag-prefix={tag_prefix(directory.name)}\n"
    )
    if args.outputs is None:
        print(outputs, end="")
    else:
        with args.outputs.open("a") as f:
            f.write(outputs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
