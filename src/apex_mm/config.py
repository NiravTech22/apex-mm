from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache(maxsize=64)
def _parse(path: str, mtime_ns: int, size: int):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def settings(name: str, root: str = "configs") -> dict:
    """Parsed configs/<name>.yaml; re-read when the file changes, copied so callers may edit."""
    path = (Path(root) / f"{name}.yaml").resolve()
    stat = path.stat()
    return deepcopy(_parse(str(path), stat.st_mtime_ns, stat.st_size))
