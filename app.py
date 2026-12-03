"""Streamlit dashboard for the procurement analytics project.
Run `python pipeline.py` first, then: streamlit run app.py
All data is SIMULATED (no real company data)."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

OUT = Path("outputs")
st.set_page_config(page_title="Procurement Analytics", layout="wide")
st.title("Procurement Analytics")
st.caption("Home-appliance components | SIMULATED data for demonstration, not real company data")

if not (OUT / "metrics.json").exists():
    st.error("Outputs not found. Run `python pipeline.py` first.")
    st.stop()

m = json.loads((OUT / "metrics.json").read_text())
abc = pd.read_csv(OUT / "abc_spend.csv")
score = pd.read_csv(OUT / "vendor_scorecard.csv")
overall = pd.read_csv(OUT / "vendor_overall.csv")
inv = pd.read_csv(OUT / "inventory_policy.csv")
sav = pd.read_csv(OUT / "savings.csv")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Spend analysis", "Vendor scorecard", "Landed cost", "Inventory plan", "Savings & negotiation"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Annual spend (Rs)", f"{m['annual_spend_rs']:,}")
    c2.metric("A-class components", f"{m['a_class_components']} of 10")
    c3.metric("Share of spend in A-class", f"{m['a_class_share_pct']}%")
    st.bar_chart(abc.set_index("component")["annual_spend"])
    st.dataframe(abc[["component", "annual_demand", "blended_landed_cost", "annual_spend",
                      "spend_share_pct", "cumulative_pct", "abc_class"]].round(1))

with tab2:
    comp = st.selectbox("Component", sorted(score["component"].unique()))
    sub = score[score["component"] == comp].sort_values("rank")
    st.bar_chart(sub.set_index("vendor")["score"])
    st.dataframe(sub[["rank", "vendor", "country", "avg_unit_price", "eff_landed_cost", "on_time_rate",
                      "avg_delay_days", "defect_rate", "score", "qualified"]].round(3))
    st.caption("Score = 40% landed cost + 30% on-time delivery + 30% quality (assumed weights). "
               "Qualified = on-time >= 70% and defects <= 5%.")
    st.subheader("Overall vendor view")
    st.dataframe(overall.round(3))

with tab3:
    comp3 = st.selectbox("Component", sorted(score["component"].unique()), key="c3")
    sub3 = score[score["component"] == comp3].set_index("vendor")
    st.bar_chart(sub3[["avg_unit_price", "eff_landed_cost"]])
    st.caption("Landed cost = unit price + freight + import duty, per good unit (defects removed). "
               "Duty and freight rates are assumptions.")
    st.write("Local vs import (volume-weighted):")
    loc = score[score["component"] == comp3].groupby("sourcing")[["eff_landed_cost", "on_time_rate", "defect_rate"]].mean()
    st.dataframe(loc.round(3))

with tab4:
    st.dataframe(inv)
    st.caption("Safety stock = z x sqrt(L x demand variance + demand^2 x lead-time variance), z = 1.65 (95%). "
               "Reorder point = demand x lead time + safety stock. EOQ uses an assumed order cost "
               "of Rs 2,500 and a holding cost of 20% of unit cost per year.")

with tab5:
    c1, c2 = st.columns(2)
    c1.metric("Savings from recommended vendors (Rs/yr)", f"{m['savings_opportunity_rs']:,}")
    c2.metric("Savings as % of spend", f"{m['savings_opportunity_pct']}%")
    st.dataframe(sav.round(1))
    st.subheader("Negotiation scenario")
    pct = st.slider("Price reduction negotiated on A-class components (%)", 0, 15, 5)
    a_spend = abc.loc[abc["abc_class"] == "A", "annual_spend"].sum()
    st.metric("Annual saving from this reduction (Rs)", f"{a_spend * pct / 100:,.0f}")