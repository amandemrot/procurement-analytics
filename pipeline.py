"""
Procurement Analytics for a home-appliance manufacturer:
vendor scorecard, landed cost, inventory planning, spend (ABC) analysis and savings.

IMPORTANT: all data is SIMULATED. No real company data is used. Vendor names are
codes, and prices, lead times, duty rates and costs are assumptions listed below.
Replace `simulate_purchase_orders()` with a real purchase-order export to use real data.

Run:  python pipeline.py

Steps
 1. Simulate 18 months of purchase orders (10 components, 4 vendors each) into SQLite
 2. Vendor performance with SQL (price, landed cost, on-time %, delay, defect rate)
 3. Weighted vendor scorecard and recommended vendor per component
 4. Landed cost comparison: local vs imported (freight and duty included)
 5. Inventory policy: safety stock, reorder point and EOQ
 6. Spend (ABC) analysis and savings opportunity
 7. Save an Excel report and CSV files to outputs/
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
OUT = Path("outputs")
DB_PATH = "procurement.db"
START, END = "2025-06-01", "2026-11-30"

# ---------------- ASSUMPTIONS (change these) ----------------
SERVICE_Z = 1.65            # 95% service level
ORDER_COST = 2500           # Rs per purchase order
HOLDING_RATE = 0.20         # yearly holding cost as a share of unit cost
DEMAND_CV = 0.15            # weekly demand variability (std / mean)
SCORE_WEIGHTS = {"cost": 0.4, "delivery": 0.3, "quality": 0.3}
MIN_ON_TIME = 0.70          # a vendor is "qualified" if on-time >= 70% ...
MAX_DEFECT = 0.05           # ... and defect rate <= 5%
# ------------------------------------------------------------

# component: (base unit price in Rs, annual demand in units)
COMPONENTS = {
    "BLDC Motor": (420, 60000),
    "Control PCB": (310, 60000),
    "Heating Element": (95, 40000),
    "Plastic Housing": (140, 60000),
    "Thermostat": (60, 40000),
    "Fan Blade": (45, 60000),
    "Wiring Harness": (55, 60000),
    "Gasket Set": (18, 100000),
    "Fasteners Kit": (12, 120000),
    "Packaging Box": (35, 60000),
}

# vendor: (country, price factor, quoted lead-time mean days, lead-time std days,
#          systematic delay days, defect rate, freight share of price, duty rate)
VENDORS = {
    "JPR-A": ("India (Jaipur)", 1.10, 8, 2, 0, 0.018, 0.02, 0.00),
    "JPR-B": ("India (Jaipur)", 1.06, 10, 3, 2, 0.030, 0.02, 0.00),
    "NCR-A": ("India (Delhi NCR)", 1.04, 12, 3, 1, 0.025, 0.03, 0.00),
    "NCR-B": ("India (Delhi NCR)", 0.98, 14, 4, 3, 0.040, 0.03, 0.00),
    "CHN-A": ("China", 0.78, 42, 8, 6, 0.045, 0.08, 0.18),
    "CHN-B": ("China", 0.74, 48, 12, 12, 0.070, 0.09, 0.18),
    "TWN-A": ("Taiwan", 0.90, 34, 5, 2, 0.015, 0.07, 0.12),
    "TWN-B": ("Taiwan", 0.86, 38, 7, 5, 0.028, 0.07, 0.12),
}
LOCAL = ["JPR-A", "JPR-B", "NCR-A", "NCR-B"]
IMPORT = ["CHN-A", "CHN-B", "TWN-A", "TWN-B"]


# ----------------------------------------------------------------------------
# 1. Simulate purchase orders and store them in SQLite
# ----------------------------------------------------------------------------
def simulate_purchase_orders(rng):
    months = pd.period_range(START, END, freq="M")
    rows = []
    po_id = 1
    for comp, (base, annual) in COMPONENTS.items():
        # each component is sourced from 2 local and 2 imported vendors
        chosen = list(rng.choice(LOCAL, 2, replace=False)) + list(rng.choice(IMPORT, 2, replace=False))
        weights = rng.dirichlet([4, 3, 2, 2])
        jitter = {v: rng.uniform(0.95, 1.05) for v in chosen}
        for m in months:
            for _ in range(2):  # two orders per month
                v = rng.choice(chosen, p=weights)
                country, pf, lt, sd, bias, defect, freight, duty = VENDORS[v]
                qty = int(annual / 12 / 2 * rng.lognormal(0, 0.10))
                price = base * pf * jitter[v] * rng.lognormal(0, 0.03)
                day = int(rng.integers(1, m.days_in_month + 1))
                promised = int(round(lt + sd))
                actual = max(1, int(round(rng.normal(lt + bias, sd))))
                rows.append((po_id, m.to_timestamp().replace(day=day).strftime("%Y-%m-%d"),
                             comp, v, country, qty, round(price, 2),
                             round(base * pf * jitter[v] * freight, 2), round(price * duty, 2),
                             promised, actual, int(rng.binomial(qty, defect))))
                po_id += 1
    return pd.DataFrame(rows, columns=[
        "po_id", "order_date", "component", "vendor", "country", "qty", "unit_price",
        "freight_per_unit", "duty_per_unit", "promised_days", "actual_days", "defective_units"])


def store_in_sqlite(df):
    con = sqlite3.connect(DB_PATH)
    df.to_sql("purchase_orders", con, if_exists="replace", index=False)
    con.close()


# ----------------------------------------------------------------------------
# 2. Vendor performance with SQL
# ----------------------------------------------------------------------------
VENDOR_SQL = """
SELECT component, vendor, country,
       COUNT(*)                                              AS orders,
       SUM(qty)                                              AS total_qty,
       SUM(unit_price * qty) / SUM(qty)                      AS avg_unit_price,
       SUM((unit_price + freight_per_unit + duty_per_unit) * qty)
           / SUM(qty - defective_units)                      AS eff_landed_cost,
       AVG(CASE WHEN actual_days <= promised_days THEN 1.0 ELSE 0.0 END) AS on_time_rate,
       AVG(MAX(actual_days - promised_days, 0))              AS avg_delay_days,
       SUM(defective_units) * 1.0 / SUM(qty)                 AS defect_rate,
       AVG(actual_days)                                      AS avg_lead_days
FROM purchase_orders
GROUP BY component, vendor
ORDER BY component, vendor
"""

BLENDED_SQL = """
SELECT component,
       SUM((unit_price + freight_per_unit + duty_per_unit) * qty) / SUM(qty - defective_units)
           AS blended_landed_cost
FROM purchase_orders
GROUP BY component
"""


def run_sql():
    con = sqlite3.connect(DB_PATH)
    vendor = pd.read_sql(VENDOR_SQL, con)
    blended = pd.read_sql(BLENDED_SQL, con)
    raw = pd.read_sql("SELECT component, vendor, actual_days FROM purchase_orders", con)
    con.close()
    lt_std = raw.groupby(["component", "vendor"])["actual_days"].std().rename("lead_days_std").reset_index()
    return vendor.merge(lt_std, on=["component", "vendor"]), blended


# ----------------------------------------------------------------------------
# 3. Vendor scorecard
# ----------------------------------------------------------------------------
def build_scorecard(vendor):
    df = vendor.copy()
    df["cost_score"] = df.groupby("component")["eff_landed_cost"].transform("min") / df["eff_landed_cost"]
    df["delivery_score"] = df["on_time_rate"]
    df["quality_score"] = (1 - df["defect_rate"] / 0.10).clip(0, 1)
    w = SCORE_WEIGHTS
    df["score"] = (w["cost"] * df["cost_score"] + w["delivery"] * df["delivery_score"]
                   + w["quality"] * df["quality_score"]) * 100
    df["qualified"] = (df["on_time_rate"] >= MIN_ON_TIME) & (df["defect_rate"] <= MAX_DEFECT)
    df["rank"] = df.groupby("component")["score"].rank(ascending=False, method="first").astype(int)
    df["sourcing"] = np.where(df["country"].str.startswith("India"), "Local", "Import")
    return df.sort_values(["component", "rank"]).reset_index(drop=True)


def overall_vendor_view(score):
    rows = []
    for (vendor, country), t in score.groupby(["vendor", "country"]):
        rows.append({
            "vendor": vendor, "country": country,
            "components_supplied": t["component"].nunique(),
            "total_qty": t["total_qty"].sum(),
            "on_time_rate": np.average(t["on_time_rate"], weights=t["orders"]),
            "defect_rate": np.average(t["defect_rate"], weights=t["total_qty"]),
            "avg_score": t["score"].mean(),
        })
    return pd.DataFrame(rows).sort_values("avg_score", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# 4. Recommended vendor, inventory policy, ABC spend, savings
# ----------------------------------------------------------------------------
def recommend(score):
    rec = []
    for comp, t in score.groupby("component"):
        pool = t[t["qualified"]] if t["qualified"].any() else t
        rec.append(pool.sort_values("score", ascending=False).iloc[0])
    return pd.DataFrame(rec).reset_index(drop=True)


def inventory_policy(rec):
    rows = []
    for _, r in rec.iterrows():
        annual = COMPONENTS[r["component"]][1]
        d = annual / 52
        sd_d = DEMAND_CV * d
        L = r["avg_lead_days"] / 7
        sd_L = r["lead_days_std"] / 7
        safety = SERVICE_Z * np.sqrt(L * sd_d ** 2 + (d ** 2) * (sd_L ** 2))
        rop = d * L + safety
        holding = HOLDING_RATE * r["eff_landed_cost"]
        eoq = np.sqrt(2 * annual * ORDER_COST / holding)
        rows.append({
            "component": r["component"], "recommended_vendor": r["vendor"],
            "avg_weekly_demand": round(d), "lead_time_weeks": round(L, 1),
            "safety_stock_units": int(round(safety)), "reorder_point_units": int(round(rop)),
            "eoq_units": int(round(eoq)), "orders_per_year": round(annual / eoq, 1),
        })
    return pd.DataFrame(rows)


def abc_and_savings(blended, rec):
    df = blended.copy()
    df["annual_demand"] = df["component"].map(lambda c: COMPONENTS[c][1])
    df["annual_spend"] = df["annual_demand"] * df["blended_landed_cost"]
    df = df.sort_values("annual_spend", ascending=False).reset_index(drop=True)
    df["spend_share_pct"] = df["annual_spend"] / df["annual_spend"].sum() * 100
    df["cumulative_pct"] = df["spend_share_pct"].cumsum()
    df["abc_class"] = np.where(df["cumulative_pct"] - df["spend_share_pct"] < 70, "A",
                       np.where(df["cumulative_pct"] - df["spend_share_pct"] < 90, "B", "C"))
    sav = df.merge(rec[["component", "vendor", "eff_landed_cost"]], on="component")
    sav = sav.rename(columns={"vendor": "recommended_vendor", "eff_landed_cost": "recommended_cost"})
    sav["saving_per_unit"] = (sav["blended_landed_cost"] - sav["recommended_cost"]).clip(lower=0)
    sav["annual_saving"] = sav["saving_per_unit"] * sav["annual_demand"]
    sav["saving_pct_of_spend"] = sav["annual_saving"] / sav["annual_spend"] * 100
    return df, sav[["component", "recommended_vendor", "blended_landed_cost", "recommended_cost",
                    "annual_spend", "annual_saving", "saving_pct_of_spend"]]


# ----------------------------------------------------------------------------
# 5. Excel report
# ----------------------------------------------------------------------------
def write_excel(sheets, path):
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        for name, df in sheets.items():
            df.round(2).to_excel(xl, sheet_name=name, index=False)
            ws = xl.sheets[name]
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(width + 3, 36)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("1/6 Simulating purchase orders and storing them in SQLite ...")
    po = simulate_purchase_orders(rng)
    store_in_sqlite(po)
    print(f"    {len(po):,} purchase orders -> {DB_PATH}")

    print("2/6 Vendor performance with SQL ...")
    vendor, blended = run_sql()

    print("3/6 Building vendor scorecard ...")
    score = build_scorecard(vendor)
    overall = overall_vendor_view(score)
    rec = recommend(score)

    print("4/6 Inventory policy (safety stock, reorder point, EOQ) ...")
    inv = inventory_policy(rec)

    print("5/6 Spend (ABC) analysis and savings ...")
    abc, savings = abc_and_savings(blended, rec)

    print("6/6 Saving the Excel report and CSV files ...")
    score_out = score[["component", "vendor", "country", "sourcing", "orders", "total_qty",
                       "avg_unit_price", "eff_landed_cost", "on_time_rate", "avg_delay_days",
                       "defect_rate", "avg_lead_days", "lead_days_std", "score", "qualified", "rank"]]
    score_out.to_csv(OUT / "vendor_scorecard.csv", index=False)
    overall.to_csv(OUT / "vendor_overall.csv", index=False)
    inv.to_csv(OUT / "inventory_policy.csv", index=False)
    abc.to_csv(OUT / "abc_spend.csv", index=False)
    savings.to_csv(OUT / "savings.csv", index=False)
    write_excel({"ABC_Spend": abc, "Vendor_Scorecard": score_out, "Vendor_Overall": overall,
                 "Inventory_Policy": inv, "Savings": savings}, OUT / "procurement_report.xlsx")

    total_spend = float(abc["annual_spend"].sum())
    total_saving = float(savings["annual_saving"].sum())
    a_items = abc[abc["abc_class"] == "A"]
    local = score_out[score_out["sourcing"] == "Local"]
    imp = score_out[score_out["sourcing"] == "Import"]
    metrics = {
        "data": "simulated",
        "purchase_orders": int(len(po)),
        "annual_spend_rs": round(total_spend),
        "a_class_components": int(len(a_items)),
        "a_class_share_pct": round(float(a_items["spend_share_pct"].sum()), 1),
        "savings_opportunity_rs": round(total_saving),
        "savings_opportunity_pct": round(total_saving / total_spend * 100, 1),
        "local_on_time_pct": round(float(np.average(local["on_time_rate"], weights=local["orders"]) * 100), 1),
        "import_on_time_pct": round(float(np.average(imp["on_time_rate"], weights=imp["orders"]) * 100), 1),
        "local_defect_pct": round(float(np.average(local["defect_rate"], weights=local["total_qty"]) * 100), 2),
        "import_defect_pct": round(float(np.average(imp["defect_rate"], weights=imp["total_qty"]) * 100), 2),
        "recommended_vendors_local": int((rec["country"].str.startswith("India")).sum()),
        "recommended_vendors_import": int((~rec["country"].str.startswith("India")).sum()),
        "assumptions": {"order_cost_rs": ORDER_COST, "holding_rate": HOLDING_RATE,
                        "service_level_z": SERVICE_Z, "demand_cv": DEMAND_CV,
                        "score_weights": SCORE_WEIGHTS},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    lines = [
        f"Purchase orders analysed: {metrics['purchase_orders']:,} (simulated)",
        f"Annual spend: Rs {metrics['annual_spend_rs']:,}",
        f"A-class: {metrics['a_class_components']} of 10 components = {metrics['a_class_share_pct']}% of spend",
        f"On-time delivery: local {metrics['local_on_time_pct']}% vs import {metrics['import_on_time_pct']}%",
        f"Defect rate: local {metrics['local_defect_pct']}% vs import {metrics['import_defect_pct']}%",
        f"Savings opportunity from recommended vendors: Rs {metrics['savings_opportunity_rs']:,} "
        f"({metrics['savings_opportunity_pct']}% of spend)",
        f"Recommended vendors: {metrics['recommended_vendors_local']} local, "
        f"{metrics['recommended_vendors_import']} import (out of 10 components)",
        "",
        "Inventory policy (recommended vendor per component):",
        inv.to_string(index=False),
        "",
        "Savings by component:",
        savings.round(1).to_string(index=False),
    ]
    summary = "\n".join(lines)
    (OUT / "RESULTS.md").write_text("```\n" + summary + "\n```\n")
    print("\n================ RESULTS (copy these) ================")
    print(summary)
    print("======================================================")


if __name__ == "__main__":
    main()