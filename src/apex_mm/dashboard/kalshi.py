"""Latest Kalshi scans. Reads the local run registry only; it never contacts Kalshi."""

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from apex_mm.core.db import connect

st.set_page_config(page_title="APEX Kalshi", layout="wide")
st.title("APEX Kalshi")
st.caption("Arbitrage research. Nothing here places orders.")
db = Path(st.sidebar.text_input("Database", os.environ.get("APEX_DB", "artifacts/apex.sqlite")))
rows = []
if db.exists():
    with connect(db) as connection:
        rows = [dict(r) for r in connection.execute(
            "SELECT id, created_at, metrics FROM runs WHERE kind='kalshi.scan' "
            "AND status='complete' ORDER BY created_at DESC LIMIT 200")]
if not rows:
    st.info("No scans here yet. Run `apex-mm kalshi scan`, or `apex-mm kalshi demo` for made-up "
            "data saved to artifacts/kalshi-demo/apex.sqlite.")
    st.stop()

runs = {r["id"]: {"at": r["created_at"], **json.loads(r["metrics"])} for r in rows}
chosen = st.sidebar.selectbox("Scan", list(runs), format_func=lambda i: runs[i]["at"][:19] + " UTC")
run = runs[chosen]
# Every leg of a synthetic run has a SYN ticker.
found = [{**x, "confirmed": key == "confirmed"} for key in ("confirmed", "unconfirmed")
         for x in run[key]]
if any(x["group"].startswith("SYN") for x in found):
    st.warning("Made-up demo data, not real markets.")
venues = sorted({x["venue"] for x in found})
venue = st.sidebar.selectbox("Venue", venues) if venues else None
shown = [x for x in found if x["venue"] == venue]
left, middle, right = st.columns(3)
left.metric("Events scanned", f"{run['stats']['events']:,}" if run["stats"] else "Saved data")
middle.metric("Confirmed twice", sum(x["confirmed"] for x in shown))
right.metric("Vanished on recheck", sum(not x["confirmed"] for x in shown))
if not shown:
    st.success("No arbitrage survived fees in this scan. That is the usual result.")
    st.stop()
st.dataframe(pd.DataFrame([{
    "Event": x["title"], "Confirmed": x["confirmed"], "Cost": float(x["cost"]),
    "Locked profit": float(x["guaranteed_profit"]), "Return": 100 * x["roi"],
    "Days": x["days"], "Basis": x["basis"]} for x in shown]), hide_index=True, width="stretch",
    column_config={"Cost": st.column_config.NumberColumn(format="$%.2f"),
                   "Locked profit": st.column_config.NumberColumn(format="$%.2f"),
                   "Return": st.column_config.NumberColumn(format="%.2f%%"),
                   "Days": st.column_config.NumberColumn(format="%.0f")})
pick = st.selectbox("Basket", range(len(shown)), format_func=lambda i: shown[i]["title"])
item = shown[pick]
st.write(f"Buy every leg. The worst outcome is **{item['worst_state']}**, which still nets "
         f"**\\${item['guaranteed_profit']}** after fees. If a leg does not fill, the rest is an "
         "open bet.")
st.dataframe(pd.DataFrame([{"Buy": x["side"].upper(), "Contract": x["label"],
                            "Ticker": x["ticker"], "Count": x["contracts"],
                            "Pay at most": x["limit"], "Total": x["cash"], "Rules": x["rules"]}
                           for x in item["legs"]]), hide_index=True, width="stretch")
