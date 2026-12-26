"""Demo: the market-making strategies on recorded Kraken books, sized for a small account.

Uses recorded days that are training data, so it is a demonstration and not evidence.
Strategies keep the parameters frozen by an earlier `mm compare` run. Fills are simulated.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from apex_mm.market.study import _map, _paths, _replay_job, _windows, load_result, source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", required=True, help="mm.compare run id")
    parser.add_argument("--day", required=True, help="UTC date of a training recording")
    parser.add_argument("--capital", type=float, required=True, help="USD")
    parser.add_argument("--order-share", type=float, default=0.08, help="of capital per quote")
    parser.add_argument("--db", type=Path, default=Path("artifacts/decision/apex.sqlite"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, _ = load_result(args.db, args.compare, "mm.compare")
    frozen, k = run["config"]["frozen"], run["config"]["k"]
    src, snapshot = source(Path("data/market"), "BTC/USD", args.day, args.day)
    meta, windows = _windows(_paths(src), 300)
    scale = 10 ** (meta["price_decimals"] + meta["qty_decimals"])
    price = (max(windows[0].bids) + min(windows[0].asks)) / 2 / 10 ** meta["price_decimals"]
    size = round(args.capital * args.order_share / price * 10 ** meta["qty_decimals"])
    config = {**run["config"]["replay"], "size": size, "queue": "conservative"}
    specs = [(name, name, params) for name, params in frozen.items()]
    rows = [r for part in _map(_replay_job, [(w, specs, k, [config]) for w in windows], 8)
            for r in part]
    out = {"synthetic": meta["synthetic"], "evidence": "none: training data, simulated fills",
           "data": snapshot, "compare_run": args.compare, "replay": config, "price": price,
           "capital": args.capital, "windows": len(windows), "market_hours": len(windows) / 12,
           "strategies": {}}
    print(f"${args.capital:,.0f}, {size / 10 ** meta['qty_decimals']:.4f} BTC per quote "
          f"(${size / 10 ** meta['qty_decimals'] * price:,.0f}), {len(windows)} windows "
          f"= {len(windows) / 12:.1f} market hours, SYNTHETIC={meta['synthetic']}")
    for name in frozen:
        own = [r for r in rows if r["label"] == name]
        equity, path = args.capital, []
        for window, r in zip(windows, own, strict=True):
            equity += r["pnl"] / scale
            path.append([datetime.fromtimestamp(window.end_ns / 1e9).isoformat(" ", "minutes"),
                         round(equity, 2)])
        gross, fees = (sum(r[key] for r in own) / scale for key in ("gross", "fees"))
        turnover = sum(r["turnover"] for r in own) / scale
        out["strategies"][name] = {
            "end": equity, "gross": gross, "fees": fees, "fills": sum(r["passive_fills"] for r in own),
            "turnover": turnover, "gross_bps": 1e4 * gross / turnover if turnover else None,
            "fee_bps": 1e4 * fees / turnover if turnover else None,
            "winning_windows": sum(r["pnl"] > 0 for r in own), "equity": path}
        s = out["strategies"][name]
        print(f"{name:7} end ${equity:,.2f}  gross {gross:+.2f}  fees {fees:.2f}  "
              f"fills {s['fills']}  gross bps {s['gross_bps']}  fee bps {s['fee_bps']}  "
              f"winning {s['winning_windows']}/{len(own)}")
        print("        " + " > ".join(f"{e:,.0f}" for _, e in path[::3]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
