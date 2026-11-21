from pathlib import Path

import yaml


def settings(name: str, root: str = "configs") -> dict:
    with (Path(root) / f"{name}.yaml").open() as stream:
        return yaml.safe_load(stream)
