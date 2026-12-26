"""Run pytest with the same ROS-safe isolation on Windows and POSIX.

`--gate` selects the full 10,000-example Hypothesis profile; `--output PATH`
also writes the complete console output to PATH as UTF-8 evidence. `--jobs N`
runs every test file in its own pytest process, N at a time, each with its own
temporary directory; the slowest files are split further, one process per test
function (they share no fixtures). The same tests run either way; any failure or
any process that collects nothing fails the run.
"""

import argparse
import ast
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Split by test function and started first, so no long process runs alone at the end.
SPLIT = ("test_layers", "test_l2", "test_backtest", "test_harness", "test_signal_backtest",
         "test_decision_engine", "test_queue_and_fees", "test_ppo_study", "test_paper", "test_replay")


def test_units() -> list[str]:
    files = sorted(Path("tests").rglob("test_*.py"))
    split = []
    for name in SPLIT:
        for path in (f for f in files if f.stem == name):
            split += [f"{path.as_posix()}::{node.name}"
                      for node in ast.parse(path.read_text(encoding="utf-8")).body
                      if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                      and node.name.lower().startswith("test")]
    return split + [f.as_posix() for f in files if f.stem not in SPLIT]


def run_unit(number: int, unit: str, environment: dict, extra: list[str]
             ) -> tuple[str, int, str, float]:
    started = time.monotonic()
    command = [sys.executable, "-m", "pytest", "-q", unit, *extra,
               f"--basetemp=artifacts/pytest-temp/{number}", "-p", "no:cacheprovider"]
    done = subprocess.run(command, env=environment, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False)
    text = done.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    return unit, done.returncode, text, time.monotonic() - started


def run_parallel(jobs: int, environment: dict, extra: list[str], emit) -> int:
    units, failed, totals = test_units(), [], {}
    started = time.monotonic()
    Path("artifacts/pytest-temp").mkdir(parents=True, exist_ok=True)
    emit(f"{len(units)} test processes, {jobs} at a time\n")
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(run_unit, i, u, environment, extra)
                   for i, u in enumerate(units)]
        for future in as_completed(futures):
            unit, code, text, seconds = future.result()
            summary = text.strip().splitlines()[-1] if text.strip() else "no output"
            for count, word in re.findall(r"(\d+) (passed|failed|error|errors|skipped|xfailed)",
                                          summary):
                totals[word] = totals.get(word, 0) + int(count)
            emit(f"{unit}: exit {code}, {seconds:.1f}s, {summary}\n")
            if code:
                failed.append(unit)
                emit(text)
    counts = ", ".join(f"{n} {word}" for word, n in sorted(totals.items()))
    emit(f"{counts} in {time.monotonic() - started:.2f}s ({len(units)} processes)\n")
    if failed:
        emit("FAILED: " + ", ".join(failed) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args, pytest_args = parser.parse_known_args()
    environment = os.environ.copy()
    for name in ("PYTHONPATH", "AMENT_PREFIX_PATH"):
        environment.pop(name, None)
    environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    if args.gate:
        environment["APEX_HYPOTHESIS_PROFILE"] = "gate"
    log = None
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        log = args.output.open("w", encoding="utf-8", newline="\n")

    def emit(line: str) -> None:
        sys.stdout.write(line)
        sys.stdout.flush()
        if log is not None:
            log.write(line)
            log.flush()

    if args.jobs > 1:
        raise SystemExit(run_parallel(args.jobs, environment, pytest_args, emit))
    command = [sys.executable, "-m", "pytest", "-q", *pytest_args]
    if log is None:
        raise SystemExit(subprocess.call(command, env=environment))
    with subprocess.Popen(
        command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as process:
        for raw in process.stdout:
            emit(raw.decode("utf-8", "replace").replace("\r\n", "\n"))
    raise SystemExit(process.returncode)
