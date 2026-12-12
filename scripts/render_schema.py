import argparse
import json
from pathlib import Path

from noob import AssetSpecification, InputSpecification, NodeSpecification, TubeSpecification

REPO_ROOT = Path(__file__).parents[1]
SCHEMA_DIR = REPO_ROOT / "schema"
TARGETS = {
    SCHEMA_DIR / "tube.schema.json": TubeSpecification,
    SCHEMA_DIR / "node.schema.json": NodeSpecification,
    SCHEMA_DIR / "asset.schema.json": AssetSpecification,
    SCHEMA_DIR / "input.schema.json": InputSpecification,
}


def render_schema(version: str) -> None:
    base_url = f"https://github.com/miniscope/noob/tree/v{version}/schema/"
    SCHEMA_DIR.mkdir(exist_ok=True)
    for path, model in TARGETS.items():
        with open(path, "w") as f:
            schema = {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$id": base_url + path.name,
                **model.model_json_schema(by_alias=True),
            }
            if model is TubeSpecification:
                # replace the default version, which has git commit qualifiers and whatnot,
                # with the release version
                schema["properties"]["noob_version"]["default"] = version
            json.dump(schema, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", help="the noob version being released, e.g. 1003.0.4")
    render_schema(parser.parse_args().version)
