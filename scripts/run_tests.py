"""Run the Windows make test target with the same isolation as POSIX."""

import os
import subprocess
import sys

if __name__ == "__main__":
    environment = os.environ.copy()
    for name in ("PYTHONPATH", "AMENT_PREFIX_PATH"):
        environment.pop(name, None)
    environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-q"], env=environment))
