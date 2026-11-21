"""Local, session-scoped read-only account terminal."""

import asyncio

import pandas as pd
import streamlit as st

from apex_mm.accounts.files import read_csv
from apex_mm.accounts.midpoint import FILL_FIELDS, QUOTE_FIELDS, analyze, totals
from apex_mm.accounts.providers import (
    ProviderError,
    accounts,
    alpaca_quotes,
    orders,
    personal_client,
    portal,
)
from apex_mm.accounts.tsx import tsx_quotes

st.set_page_config(page_title="Account executions · APEX-MM", layout="wide")
st.title("Account executions")
st.caption(
    "Compare your execution price with the preceding bid/ask midpoint. Positive cost means you paid above midpoint on a buy or received below midpoint on a sale."
)


def forget_orders():
    st.session_state.pop("order_data", None)


def forget_accounts():
    st.session_state.pop("linked_accounts", None)
    st.session_state.pop("selected_account", None)
    forget_orders()


source = st.radio(
    "Execution source", ["Connected brokerage", "Individual fills CSV"], horizontal=True
)
rows = None
try:
    if source == "Connected brokerage":
        st.write(
            "Use your SnapTrade Personal API key. Authenticate with Wealthsimple or another supported broker in the hosted connection portal."
        )
        client_id = st.text_input("SnapTrade client ID", type="password", on_change=forget_accounts)
        consumer_key = st.text_input(
            "SnapTrade consumer key", type="password", on_change=forget_accounts
        )
        if client_id and consumer_key:
            client = personal_client(client_id, consumer_key)
            if st.button("Connect a brokerage"):
                st.link_button("Open read-only connection portal", portal(client))
            if st.button("Refresh account list"):
                forget_orders()
                st.session_state.linked_accounts = accounts(client)
            if "linked_accounts" in st.session_state:
                choices = dict(st.session_state.linked_accounts)
                if choices:
                    selected = st.selectbox(
                        "Account",
                        list(choices),
                        format_func=choices.get,
                        key="selected_account",
                        on_change=forget_orders,
                    )
                    days = st.number_input(
                        "Order lookback (days)", 1, 30, 7, on_change=forget_orders
                    )
                    if st.button("Load orders"):
                        forget_orders()
                        st.session_state.order_data = orders(client, selected, days)
                    if "order_data" in st.session_state:
                        rows, as_of = st.session_state.order_data
                        st.caption(
                            f"Broker data as of {as_of or 'unknown'} · {len(rows)} orders returned"
                        )
                        st.write(
                            "SnapTrade reports order-average prices. A comparison at the reported execution time is approximate when an order filled in parts."
                        )
                else:
                    st.info("No linked accounts found. Complete the connection portal and refresh.")
    else:
        st.caption(
            "One row per execution, from one account. Required columns: " + ", ".join(FILL_FIELDS)
        )
        fills_file = st.file_uploader("Individual executions", type="csv")
        if fills_file:
            rows = read_csv(fills_file.getvalue())

    if rows is not None:
        if not rows:
            st.info("No executions in this selection.")
            st.stop()
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.subheader("Historical benchmark")
        method = st.radio(
            "Quote source",
            [
                "Quote CSV (Canada or US)",
                "IBKR Toronto Stock Exchange",
                "Alpaca historical US quotes",
            ],
            horizontal=True,
        )
        ibkr = method.startswith("IBKR")
        whole_seconds = ibkr or (
            method.startswith("Quote CSV")
            and st.checkbox("Quote timestamps are truncated to whole seconds")
        )
        age = st.number_input("Maximum quote age (ms)", 1, 60000, 2000 if whole_seconds else 1000)
        quotes = None
        if method.startswith("Quote CSV"):
            st.caption(
                "Use one named feed and the same listing and currency as the executions. Columns: "
                + ", ".join(QUOTE_FIELDS)
            )
            quote_file = st.file_uploader("Timestamped bid/ask quotes", type="csv")
            if quote_file:
                quotes = read_csv(quote_file.getvalue(), quotes=True)
        elif ibkr:
            st.caption(
                "CAD listings on XTSE. Uses venue quotes from the last completed second via your local IBKR TWS or Gateway with Level 1 data access."
            )
            port = st.number_input("Local IBKR API port", 1, 65535, 7497)
            client_id = st.number_input("IBKR API client ID", 1, 2147483647, 73)
            if st.button("Fetch TSX quotes and compare"):
                quotes = asyncio.run(tsx_quotes(rows, port, client_id))
        else:
            feed = st.selectbox(
                "Market feed",
                ["sip", "iex"],
                format_func=lambda f: "US consolidated SIP" if f == "sip" else "IEX venue only",
            )
            key = st.text_input("Alpaca key ID", type="password")
            secret = st.text_input("Alpaca secret", type="password")
            if st.button("Fetch quotes and compare", disabled=not (key and secret)):
                quotes = alpaca_quotes(rows, key, secret, feed, age)
        if quotes is not None:
            report = analyze(rows, quotes, age, whole_second_quotes=whole_seconds)
            summary = totals(report)
            count = sum(r["matched"] for r in summary)
            st.metric("Executions with a usable benchmark", f"{count} / {len(report)}")
            if summary:
                st.dataframe(pd.DataFrame(summary), hide_index=True)
            st.caption(
                "Costs exclude fees and FX. Weighted basis points use matched midpoint notional. Unmatched rows retain their reason."
            )
            frame = pd.DataFrame(report)
            st.dataframe(frame, hide_index=True)
            st.download_button(
                "Download comparison",
                frame.to_csv(index=False),
                "midpoint-report.csv",
                "text/csv",
                on_click="ignore",
            )
except (ValueError, ProviderError) as exc:
    st.error(str(exc))
