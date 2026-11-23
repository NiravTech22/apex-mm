"""Run pytest with the same ROS-safe isolation on Windows and POSIX.

`--gate` selects the full 10,000-example Hypothesis profile; `--output PATH`
also writes the complete console output to PATH as UTF-8 evidence.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--output", type=Path)
    args, pytest_args = parser.parse_known_args()
    environment = os.environ.copy()
    for name in ("PYTHONPATH", "AMENT_PREFIX_PATH"):
        environment.pop(name, None)
    environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    if args.gate:
        environment["APEX_HYPOTHESIS_PROFILE"] = "gate"
    command = [sys.executable, "-m", "pytest", "-q", *pytest_args]
    if args.output is None:
        raise SystemExit(subprocess.call(command, env=environment))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(
        command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as process, args.output.open("w", encoding="utf-8", newline="\n") as log:
        for raw in process.stdout:
            line = raw.decode("utf-8", "replace").replace("\r\n", "\n")
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
    raise SystemExit(process.returncode)
