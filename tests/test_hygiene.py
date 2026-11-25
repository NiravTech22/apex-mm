"""Repository hygiene: read-only brokerage boundary, text encoding, and secret-free configs."""

import ast
import inspect
import re
from pathlib import Path

from apex_mm.accounts import providers, tsx

ROOT = Path(__file__).parents[1]
SOURCE_DIRS = [ROOT / "src", ROOT / "scripts"]

# Order-entry surface of the SDKs this project imports (SnapTrade, ib_async, Alpaca REST).
FORBIDDEN_ATTRIBUTES = {
    "trading",
    "place_order",
    "place_force_order",
    "place_bracket_order",
    "place_oco_order",
    "place_mleg_order",
    "replace_order",
    "cancel_order",
    "cancel_user_account_order",
    "modify_order",
    "submit_order",
    "placeOrder",
    "cancelOrder",
    "whatIfOrder",
    "bracketOrder",
    "reqGlobalCancel",
}
# Simulated-exchange code legitimately submits and cancels synthetic orders.
SIMULATION_PACKAGES = {"exchange", "simulator", "environments", "baselines", "training", "risk"}


def python_files():
    for directory in SOURCE_DIRS:
        yield from sorted(directory.rglob("*.py"))


def test_brokerage_wrapper_exposes_only_read_operations():
    public = {
        name
        for name, value in vars(providers).items()
        if not name.startswith("_")
        and (inspect.isfunction(value) or inspect.isclass(value))
        and getattr(value, "__module__", "") == providers.__name__
    }
    assert public == {"ProviderError", "personal_client", "portal", "accounts", "orders", "positions",
                      "alpaca_quotes"}
    order_words = re.compile(r"place|submit|cancel|replace|modify|amend|trade|buy|sell", re.IGNORECASE)
    assert not [name for name in public if order_words.search(name)]
    tsx_public = {n for n, v in vars(tsx).items() if inspect.iscoroutinefunction(v)}
    assert tsx_public == {"tsx_quotes"}


def test_no_code_path_calls_order_entry():
    violations = []
    for path in python_files():
        relative = path.relative_to(ROOT)
        if SIMULATION_PACKAGES & set(relative.parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        violations += [f"{relative}:{node.lineno} {why}" for node in ast.walk(tree)
                       if (why := _order_entry(node))]
    assert violations == []


def _order_entry(node) -> str | None:
    """Return why an AST node reaches order entry or a write-capable session."""
    if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES:
        return f".{node.attr}"
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and re.search(r"/v2/orders|/orders/place", node.value)
    ):
        return repr(node.value)
    required = {"connection_type": "read", "readonly": True}
    if isinstance(node, ast.keyword) and node.arg in required:
        value = node.value.value if isinstance(node.value, ast.Constant) else None
        if value != required[node.arg] or type(value) is not type(required[node.arg]):
            return f"{node.arg} is not {required[node.arg]!r}"
    return None


def test_docs_have_no_mojibake():
    bad = []
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*"))]:
        if not path.is_file():
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue  # binary figures
        for marker in ("Â", "â€", "﻿"):
            if marker in text:
                bad.append(f"{path.relative_to(ROOT)} contains {marker!r}")
    assert bad == []


def _is_binary_mode(call: ast.Call) -> bool:
    modes = [a for a in call.args[:1] if isinstance(a, ast.Constant)]
    modes += [k.value for k in call.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)]
    return any(isinstance(m.value, str) and "b" in m.value for m in modes)


def test_text_io_declares_utf8():
    missing = []
    for path in python_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            has_encoding = any(k.arg == "encoding" for k in node.keywords)
            if name in ("write_text", "read_text") and not has_encoding:
                missing.append(f"{path.relative_to(ROOT)}:{node.lineno} {name}")
            elif name == "open" and isinstance(func, ast.Attribute) and not has_encoding:
                # Path.open(mode): mode is the first positional argument.
                if not _is_binary_mode(node) and getattr(func.value, "id", "") not in ("zipfile",):
                    missing.append(f"{path.relative_to(ROOT)}:{node.lineno} .open")
            elif name == "open" and isinstance(func, ast.Name) and not has_encoding:
                mode = node.args[1:2] + [k.value for k in node.keywords if k.arg == "mode"]
                if not any(isinstance(m, ast.Constant) and "b" in str(m.value) for m in mode):
                    missing.append(f"{path.relative_to(ROOT)}:{node.lineno} open")
            elif name == "to_csv" and (node.args or node.keywords) and node.args and not has_encoding:
                missing.append(f"{path.relative_to(ROOT)}:{node.lineno} to_csv")
    assert missing == []


def test_configs_and_fixtures_hold_no_secrets():
    pattern = re.compile(
        r"(hooks\.slack\.com/services/\w|xox[bap]-|sk_live_|AKIA[0-9A-Z]{16}|"
        r"password\s*[:=]\s*\S+|[\w.+-]+@(?!example\.(?:com|org))[\w-]+\.[\w.]+)",
        re.IGNORECASE,
    )
    found = []
    for directory in (ROOT / "configs", ROOT / "tests" / "fixtures"):
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                text = path.read_bytes().decode("utf-8", "ignore")
                found += [f"{path.relative_to(ROOT)}: {m.group(0)}" for m in pattern.finditer(text)]
    assert found == []
