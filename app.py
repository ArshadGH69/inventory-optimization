"""Explore a matched pair of simulated 12-week trajectories."""
import json
import pandas as pd
import streamlit as st
from evaluate import ROOT, policies
from store import episode

st.set_page_config(page_title="Stockroom | Replenishment", layout="wide")
data = json.loads((ROOT / "policy.json").read_text())
choices = policies(data)
st.caption("STOCKROOM    /    POLICY COMPARISON")
st.title("Can a learned policy beat a reorder rule?")
st.write("Choose a demand scenario. Each policy faces exactly the same customers and two-day delivery delay.")
left, middle, right = st.columns(3)
compare = left.selectbox("Compare Double DQN with", list(choices)[1:])
seed = middle.number_input("Scenario seed", min_value=0, max_value=999999, value=5000)
scale = right.slider("Demand multiplier", 0.5, 1.5, 1., .05)
rows = []
for label in ["Double DQN", compare]:
    df = pd.DataFrame(episode(choices[label], seed, scale))
    df["policy"] = label
    df["cumulative profit"] = df.profit.cumsum()
    rows.append(df)
all_days = pd.concat(rows, ignore_index=True)
for column, df in zip(st.columns(2), rows):
    with column:
        st.subheader(df.policy.iloc[0])
        a, b, c = st.columns(3)
        a.metric("Profit", f"{df.profit.sum():,.0f}")
        b.metric("Fill rate", f"{100 * df.sold.sum() / max(1, df.demand.sum()):.2f}%")
        c.metric("Units lost", int(df.lost.sum()))
metric = st.radio("Daily measure", ["cumulative profit", "closing", "ordered", "lost"], horizontal=True)
st.line_chart(all_days.pivot(index="day", columns="policy", values=metric), color=["#06756A", "#C86629"])
st.caption("One scenario can be misleading. The table below uses the original demand level and 200 held-out paths.")
report = json.loads((ROOT / "results.json").read_text())
st.dataframe(pd.DataFrame({k: report[k] for k in choices}).T, width="stretch")
st.download_button("Download both daily logs", all_days.to_csv(index=False), "inventory.csv", "text/csv")
with st.expander("How to read the experiment"):
    st.write("Profit uses an 8-unit margin after purchase cost. Holding costs 0.7 per unit and each lost sale costs 5. "
             "Fill rate is the fraction of demand served immediately. Lost sales do not roll over. "
             "The policies stay fixed as you change demand, so this is a stress test.")
