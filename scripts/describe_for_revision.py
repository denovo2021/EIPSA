# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy"]
# ///
"""Descriptive checks for the WMHP revision (Reviewer 2, comments on L.138/142, L.147, L.236, L.242, L.280).

1. Scale of the V-Dem polarization estimate (v2smpolsoc) in all country-years of V-Dem v15.
2. Number of V-Dem experts per country-year in the 37 countries, and the yearly series for
   Iceland, Finland and Slovakia (the largest increases in polarization, 2019-2023).
3. Countries above or below the median of polarization in 2019 and of mean stringency in 2020-2021.
4. Weekly or monthly reporting of excess mortality, and agreement of three annual excess mortality measures.

usage: uv run describe_for_revision.py VDEM_CSV PANEL_CSV OWID_EXCESS_CSV OUT_JSON
(polarization is reported with V-Dem's sign reversed, so that higher values mean more polarization)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

LOC2ISO = {
    "Australia": "AUS", "Austria": "AUT", "Belgium": "BEL", "Canada": "CAN", "Chile": "CHL",
    "Colombia": "COL", "Costa Rica": "CRI", "Czechia": "CZE", "Denmark": "DNK", "Estonia": "EST",
    "Finland": "FIN", "France": "FRA", "Germany": "DEU", "Greece": "GRC", "Hungary": "HUN",
    "Iceland": "ISL", "Ireland": "IRL", "Israel": "ISR", "Italy": "ITA", "Japan": "JPN",
    "South Korea": "KOR", "Latvia": "LVA", "Lithuania": "LTU", "Luxembourg": "LUX", "Mexico": "MEX",
    "Netherlands": "NLD", "New Zealand": "NZL", "Norway": "NOR", "Poland": "POL", "Portugal": "PRT",
    "Slovakia": "SVK", "Slovenia": "SVN", "Spain": "ESP", "Sweden": "SWE", "Switzerland": "CHE",
    "United Kingdom": "GBR", "United States": "USA",
}


def main() -> None:
    vdem_csv, panel_csv, owid_csv, out_json = sys.argv[1:5]
    res: dict = {}

    # 1. Scale of the V-Dem estimate ---------------------------------------------------------
    cols = ["country_text_id", "year", "v2smpolsoc", "v2smpolsoc_codelow", "v2smpolsoc_codehigh",
            "v2smpolsoc_mean", "v2smpolsoc_nr"]
    v = pd.read_csv(vdem_csv, usecols=cols, low_memory=False).dropna(subset=["v2smpolsoc"])
    pol = -v["v2smpolsoc"]
    res["vdem_scale"] = {
        "country_years": int(len(v)), "countries": int(v.country_text_id.nunique()),
        "years": [int(v.year.min()), int(v.year.max())],
        "mean_reversed": round(float(pol.mean()), 2), "sd": round(float(pol.std()), 2),
        "min_reversed": round(float(pol.min()), 2), "max_reversed": round(float(pol.max()), 2),
        "expert_rating_mean_range_0to4": [round(float(v.v2smpolsoc_mean.min()), 2),
                                          round(float(v.v2smpolsoc_mean.max()), 2)],
    }

    # 2. Number of experts ---------------------------------------------------------------------
    iso37 = sorted(set(LOC2ISO.values()))
    o = v[v.country_text_id.isin(iso37) & v.year.between(2019, 2024)].copy()
    outc = o[o.year.between(2021, 2023)]
    res["experts"] = {
        "median_2019_2024": float(o.v2smpolsoc_nr.median()),
        "range_2019_2024": [float(o.v2smpolsoc_nr.min()), float(o.v2smpolsoc_nr.max())],
        "outcome_years_2021_2023": int(len(outc)),
        "outcome_lt5": sorted(f"{r.country_text_id}-{r.year}" for r in outc.itertuples() if r.v2smpolsoc_nr < 5),
        "outcome_le3": sorted(f"{r.country_text_id}-{r.year}" for r in outc.itertuples() if r.v2smpolsoc_nr <= 3),
    }
    series = {}
    for c in ["ISL", "FIN", "SVK"]:
        s = v[(v.country_text_id == c) & v.year.between(2015, 2024)].sort_values("year")
        series[c] = [{"year": int(r.year), "polarization": round(-r.v2smpolsoc, 3),
                      "interval68": [round(-r.v2smpolsoc_codehigh, 3), round(-r.v2smpolsoc_codelow, 3)],
                      "mean_expert_rating_0to4": round(r.v2smpolsoc_mean, 2), "experts": int(r.v2smpolsoc_nr)}
                     for r in s.itertuples()]
    res["series"] = series

    # 3. Quadrants of Figure 2 -----------------------------------------------------------------
    p = pd.read_csv(panel_csv)
    p = p[p.iso3.isin(iso37)]
    x = -p[p.year == 2019].set_index("iso3")["v2smpolsoc"]
    y = p[p.year.isin([2020, 2021])].groupby("iso3")["stringency_mean"].mean()
    d = pd.DataFrame({"pol2019": x, "stringency_2020_21": y}).dropna()
    b1, b0 = np.polyfit(d.pol2019, d.stringency_2020_21, 1)
    d["residual"] = d.stringency_2020_21 - (b0 + b1 * d.pol2019)
    mx, my = d.pol2019.median(), d.stringency_2020_21.median()
    hi_x, hi_y = d.pol2019 >= mx, d.stringency_2020_21 >= my
    quad = {"high_pol_high_str": d[hi_x & hi_y], "low_pol_low_str": d[~hi_x & ~hi_y],
            "high_pol_low_str": d[hi_x & ~hi_y], "low_pol_high_str": d[~hi_x & hi_y]}
    res["figure2"] = {
        "n": int(len(d)), "r": round(float(d.corr().iloc[0, 1]), 3), "slope": round(float(b1), 2),
        "median_pol2019": round(float(mx), 2), "median_stringency": round(float(my), 1),
        "quadrants": {k: [{"iso3": i, "pol2019": round(r.pol2019, 2), "stringency": round(r.stringency_2020_21, 1),
                           "residual": round(r.residual, 1)} for i, r in q.sort_values("residual").iterrows()]
                      for k, q in quad.items()},
    }

    # 4. Excess mortality ----------------------------------------------------------------------
    raw = pd.read_csv(owid_csv, parse_dates=["date"])
    raw = raw[raw.location.isin(LOC2ISO)].copy()
    raw["iso3"] = raw.location.map(LOC2ISO)
    raw["year"] = raw.date.dt.year
    unit = raw.groupby("iso3").time_unit.agg(lambda s: "/".join(sorted(s.dropna().unique())))
    base = (raw[raw.year == 2020][["iso3", "time", "average_deaths_2015_2019_all_ages"]]
            .rename(columns={"average_deaths_2015_2019_all_ages": "avg_base"}))
    r = raw[raw.year.between(2020, 2022)].merge(base, on=["iso3", "time"], how="left")
    g_all = r.groupby(["iso3", "year"])
    g_ok = r[r.avg_base.notna()].groupby(["iso3", "year"])
    m = pd.DataFrame({
        "mean_weekly_avg2015_19": g_all.p_scores_all_ages.mean(),
        "annual_avg2015_19": 100 * (g_ok.deaths_since_2020_all_ages.sum() - g_ok.avg_base.sum()) / g_ok.avg_base.sum(),
        "annual_projected": 100 * g_all.excess_proj_all_ages.sum() / g_all.projected_deaths_since_2020_all_ages.sum(),
    }).reset_index()
    used = p[["iso3", "year", "p_score_mean"]].merge(m, on=["iso3", "year"])
    assert np.allclose(used.p_score_mean, used.mean_weekly_avg2015_19), "published exposure not reproduced"
    cm = m[["mean_weekly_avg2015_19", "annual_avg2015_19", "annual_projected"]]
    res["excess_mortality"] = {
        "weekly": sorted(unit[unit.str.contains("weekly")].index), "monthly": sorted(unit[unit.str.contains("monthly")].index),
        "country_years_2020_2022": int(len(m)),
        "corr": cm.corr().round(4).to_dict(),
        "mean": cm.mean().round(2).to_dict(), "sd": cm.std().round(2).to_dict(),
        "mean_abs_diff_weekly_vs_annual": round(float((cm.iloc[:, 0] - cm.iloc[:, 1]).abs().mean()), 2),
        "mean_diff_avg_vs_projected": round(float((cm.iloc[:, 1] - cm.iloc[:, 2]).mean()), 2),
    }

    with open(out_json, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ["vdem_scale", "experts"]}, indent=1))
    print(json.dumps({"figure2_medians": [res["figure2"]["median_pol2019"], res["figure2"]["median_stringency"]],
                      "r": res["figure2"]["r"]}))
    for k, q in res["figure2"]["quadrants"].items():
        print(k, [e["iso3"] for e in q])
    print(json.dumps({k: res["excess_mortality"][k] for k in ["monthly", "mean", "mean_abs_diff_weekly_vs_annual", "mean_diff_avg_vs_projected"]}))
    print("corr", res["excess_mortality"]["corr"])


if __name__ == "__main__":
    main()
