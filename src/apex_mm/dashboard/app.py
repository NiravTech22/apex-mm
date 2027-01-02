from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from stable_baselines3 import PPO

from apex_mm.baselines.policies import Classical
from apex_mm.environments.market_making_env import ACTIONS, CANCEL, REDUCE
from apex_mm.simulator.market import REGIMES, STRESSES
from apex_mm.training.evaluate import environment

st.set_page_config(page_title="APEX-MM Research", layout="wide")
st.title("APEX-MM")
st.caption("Market-making research terminal · Synthetic exchange · Prices and P&L in ticks")
page = st.sidebar.radio(
    "Workspace",
    [
        "Market microstructure",
        "Agent",
        "Model training",
        "Strategy comparison",
        "Risk",
        "Experiment explorer",
        "Decision engine",
    ],
)
if page == "Decision engine":
    from apex_mm.dashboard.decision import page as decision_page

    decision_page(st)
    st.stop()
st.sidebar.caption("Personal account execution analysis: run `make accounts` locally.")
runs = sorted(p.parent for p in Path("experiments").glob("*/manifest.json"))
run = st.sidebar.selectbox("Experiment", runs, format_func=lambda p: p.name) if runs else None
reference = Path("artifacts/reference")
if run:
    import json

    reference = Path(json.loads((run / "manifest.json").read_text(encoding="utf-8"))["reference"])


@st.cache_resource
def load_policy(path, mtime):
    return PPO.load(path, device="cpu")


def chart(fig, name):
    st.plotly_chart(
        fig,
        width="stretch",
        config={"displaylogo": False, "toImageButtonOptions": {"filename": name, "format": "png"}},
    )


if page in ("Market microstructure", "Agent"):
    regime = st.sidebar.selectbox("Market regime", [*REGIMES, "switching", *STRESSES])
    seed = st.sidebar.number_input("Session seed", 0, 1000000, 50000)
    policy_path = reference / "policy.zip"
    name = st.sidebar.selectbox(
        "Policy", (["ppo"] if policy_path.exists() else []) + ["fixed", "skew", "as"]
    )
    key = (regime, seed, name, str(reference))
    if st.session_state.get("session_key") != key or st.sidebar.button("Restart session"):
        env = environment(profile="legacy", regime=regime)  # rules of the archived study
        obs, _ = env.reset(seed=seed)
        st.session_state.update(session_key=key, env=env, obs=obs, probability=None)
    e = st.session_state.env
    playing = st.sidebar.toggle("Run simulation")
    advance = st.sidebar.button("Advance one second", disabled=playing or e.t == e.steps)

    @st.fragment(run_every=1.0 if playing else None)
    def live():
        if (advance or playing) and e.t < e.steps:
            if name == "ppo":
                policy = load_policy(str(policy_path), policy_path.stat().st_mtime_ns)
                obs = st.session_state.obs
                action = int(policy.predict(obs, deterministic=True)[0])
                with torch.no_grad():
                    dist = policy.policy.get_distribution(policy.policy.obs_to_tensor(obs)[0])
                    st.session_state.probability = dist.distribution.probs[0, action].item()
            else:
                action = Classical(name).action(e)
            st.session_state.obs = e.step(action)[0]
        st.header(page)
        st.caption(f"Session {seed} · {regime} · {name} · {e.t} / {e.steps} seconds")
        if page == "Market microstructure":
            cols = st.columns(4)
            for col, label, value in zip(
                cols,
                ["Best bid", "Best ask", "Spread", "Midprice"],
                [e.book.best("buy"), e.book.best("sell"), e.book.spread, e.mid],
                strict=True,
            ):
                col.metric(label, value)
            depth = pd.DataFrame(
                [(s, p, q) for s in ("buy", "sell") for p, q in e.book.depth(s)],
                columns=["Side", "Price", "Quantity"],
            )
            chart(
                px.bar(
                    depth,
                    x="Price",
                    y="Quantity",
                    color="Side",
                    title="Resting depth",
                    color_discrete_map={"buy": "#158875", "sell": "#bc5942"},
                ),
                "order-book",
            )
            st.caption(f"Signed executed volume, last four seconds  {sum(e.flow[-4:])}")
            st.subheader("Recent trades")
            st.dataframe(
                [
                    {
                        "Time (ms)": t.timestamp,
                        "Price": t.price,
                        "Size": t.quantity,
                        "Aggressor": t.side,
                        "Maker": t.maker,
                    }
                    for t in e.book.trades[-12:][::-1]
                ]
            )
        else:
            r = e.history[-1] if e.history else {}
            cols = st.columns(3)
            cols[0].metric("Inventory", e.account.inventory)
            cols[1].metric("Realized P&L", f"{r.get('realized', 0):.2f}")
            cols[2].metric("Unrealized P&L", f"{r.get('unrealized', 0):.2f}")
            action = r.get("action")
            if action is not None:
                choice = (
                    "cancel"
                    if action == CANCEL
                    else "reduce inventory"
                    if action == REDUCE
                    else f"bid offset, ask offset, size = {ACTIONS[action]}"
                )
                st.write(f"Selected action · {choice}")
                if st.session_state.probability is not None:
                    st.write(f"Action probability · {st.session_state.probability:.1%}")
            st.subheader("Outstanding quotes")
            st.dataframe(
                [
                    {"Side": o.side, "Price": o.price_ticks, "Remaining": o.remaining_quantity}
                    for o in e.live
                    if o.status in ("partial", "open")
                ]
            )

    live()
elif page == "Model training":
    st.header(page)
    paths = sorted(reference.glob("*/progress.csv"))
    if paths:
        for p in paths:
            st.subheader(p.parent.name.title())
            df = pd.read_csv(p)
            keys = st.multiselect(
                "Series", list(df.columns), ["rollout/ep_rew_mean", "eval/mean_reward"], key=str(p)
            )
            if keys:
                chart(px.line(df, x="time/total_timesteps", y=keys, markers=True), p.parent.name)
            st.caption(
                "Checkpoints · "
                + ", ".join(x.name for x in (p.parent / "checkpoints").glob("*.zip"))
            )
    else:
        st.info("Train a reference policy to view training curves.")
elif not run:
    st.info("Run the holdout study to open experiment results.")
else:
    data = pd.read_csv(run / "episodes.csv")
    scenario = st.sidebar.selectbox("Scenario", sorted(data.scenario.unique()))
    subset = data[data.scenario == scenario]
    selection = st.sidebar.multiselect(
        "Strategies", sorted(subset.strategy.unique()), ["ppo", "fixed", "skew", "as"]
    )
    sub = subset[subset.strategy.isin(selection)]
    st.header(page)
    if page == "Strategy comparison":
        paths = pd.read_csv(run / "traces.csv")
        paths = paths[(paths.scenario == scenario) & (paths.strategy.isin(selection))]
        st.caption("Matched session paths · market seed 50000")
        for y in ("equity", "inventory"):
            chart(px.line(paths, x="step", y=y, color="strategy"), y)
        chart(px.box(sub, x="strategy", y="pnl", points="all"), "pnl-distribution")
    elif page == "Risk":
        summary = pd.read_csv(run / "summary.csv")
        st.dataframe(
            summary[(summary.scenario == scenario) & (summary.strategy.isin(selection))][
                [
                    "strategy",
                    "var95",
                    "cvar95",
                    "mean_max_drawdown",
                    "mean_peak_inventory",
                    "breaker_rate",
                    "mean_rejects",
                ]
            ]
        )
        chart(
            px.scatter(
                sub, x="max_inventory", y="max_drawdown", color="strategy", hover_data=["seed"]
            ),
            "risk",
        )
    else:
        others = st.multiselect(
            "Compare experiments", runs, default=[run], format_func=lambda p: p.name
        )
        if others:
            rows = pd.concat(
                [pd.read_csv(p / "summary.csv").assign(experiment=p.name) for p in others]
            )
            st.dataframe(rows[(rows.scenario == scenario) & (rows.strategy.isin(selection))])
        st.download_button(
            "Export episode metrics", sub.to_csv(index=False), "episodes.csv", "text/csv"
        )
        st.download_button(
            "Export paired comparisons", (run / "paired.csv").read_bytes(), "paired.csv", "text/csv"
        )
