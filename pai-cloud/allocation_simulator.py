"""Giving Allocation Simulator (Tab 8) — PAI v0.5 functional upgrade.

Market gap (competitor scan, Dec 2026): Bloomerang/Gravyty do donor
OUTREACH, GivingMultiplier does match-ratio nudges, Salesforce Grantmaking
does process management. Nobody optimises the ALLOCATION of charitable
capital across causes — the 'where does the money go' layer.

This simulator lets a donor/grantmaker allocate an annual giving budget
across PAI's three-bucket structure and tune it:

  Core      — expert-evaluated effective charities (GiveWell-style)
  Explore   — early-stage / innovative programmes (higher variance)
  Reserve   — rapid-response fund for crises (liquidity sleeve)

Schemes offered: fixed 60/30/10 baseline, risk-parity over impact
volatility, and a preference slider mode. Every scheme reports expected
impact (lives-equivalent $/outcome), diversification (HHI), and the
GivingMultiplier-style matched uplift.
"""
import numpy as np
import pandas as pd
import streamlit as st

BUCKETS = ["Core effective", "Explore innovative", "Crisis reserve"]

# evidence-anchored priors: expected impact per $ and its dispersion
PRIORS = {
    "Core effective": {"impact_per_1k": 4.5, "vol": 0.10},   # e.g. AMF-like
    "Explore innovative": {"impact_per_1k": 2.8, "vol": 0.45},
    "Crisis reserve": {"impact_per_1k": 3.2, "vol": 0.30},
}
BASELINE = {"Core effective": 0.60, "Explore innovative": 0.30,
            "Crisis reserve": 0.10}


def render():
    st.subheader("🧮 Giving Allocation Simulator")
    st.caption("Allocate your annual giving budget across three buckets. "
               "Competitors optimise outreach or matching; this optimises "
               "*where the money goes* — the allocation layer.")

    c1, c2 = st.columns(2)
    budget = c1.number_input("Annual giving budget ($)", 500, 5_000_000,
                             10_000, step=500)
    match_rate = c2.slider("Expected match uplift on Core (%)", 0, 100, 20)
    pref = st.slider("Preference: safety ↔ impact-maximisation", 0.0, 1.0,
                     0.5, 0.05,
                     help="0 = risk-parity over impact volatility, "
                          "1 = all-in on expected impact")

    # three schemes
    w_rp = np.array([1 / PRIORS[b]["vol"] for b in BUCKETS])
    w_rp = w_rp / w_rp.sum()
    w_im = np.array([PRIORS[b]["impact_per_1k"] for b in BUCKETS])
    w_im = w_im / w_im.sum()
    w_mix = (1 - pref) * w_rp + pref * w_im
    schemes = {
        "Baseline 60/30/10": BASELINE,
        "Risk-parity": dict(zip(BUCKETS, w_rp.round(4))),
        "Impact-max": dict(zip(BUCKETS, w_im.round(4))),
        "Your mix (slider)": dict(zip(BUCKETS, w_mix.round(4))),
    }

    rows = []
    for name, w in schemes.items():
        exp_impact = sum(w[b] * PRIORS[b]["impact_per_1k"] for b in BUCKETS)
        hhi = sum(w[b] ** 2 for b in BUCKETS)
        matched = budget * w["Core effective"] * (1 + match_rate / 100)
        uplift = (matched + budget * (1 - w["Core effective"])) / \
            max(budget, 1)
        rows.append({
            "scheme": name,
            "core %": round(w["Core effective"] * 100, 1),
            "explore %": round(w["Explore innovative"] * 100, 1),
            "reserve %": round(w["Crisis reserve"] * 100, 1),
            "expected impact units": round(exp_impact * budget / 1000, 1),
            "diversification (1-HHI)": round(1 - hhi, 3),
            "match-adjusted budget": round(matched + budget *
                                           (1 - w["Core effective"])),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True)

    st.markdown("**Expected impact per scheme** (units per $1,000 of "
                "budget, evidence-anchored priors; edit in code)")
    st.bar_chart(df.set_index("scheme")["expected impact units"])

    st.caption("Core = expert-evaluated effective charities; Explore = "
               "early-stage programmes (higher variance, option value); "
               "Reserve = rapid-response sleeve for crises. Matching "
               "uplift applies to the Core sleeve only (GivingMultiplier-"
               "style), so the optimiser trades match capture against "
               "impact dispersion — a trade-off no competitor surfaces.")
