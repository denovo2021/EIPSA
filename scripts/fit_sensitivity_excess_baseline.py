# /// script
# requires-python = ">=3.11"
# dependencies = ["pymc>=5.10,<6", "arviz>=0.17,<1", "pandas", "numpy", "pyarrow"]
# ///
"""Sensitivity analysis for the excess mortality exposure (WMHP revision, Reviewer 2).

The main model uses the annual mean of the weekly (monthly for Costa Rica and Japan)
all-age P-score published by Our World in Data as `p_scores_all_ages`, whose expected
deaths are the 2015-2019 average for the same week or month. This script refits the
main model, unchanged except for the excess mortality exposure, with:

  original     : annual mean of weekly P-scores, 2015-2019 average baseline (as published)
  annual_avg   : annual P-score from annual totals, 100 * sum(observed - expected) / sum(expected),
                 same 2015-2019 average baseline
  annual_proj  : annual P-score from annual totals, with the projected baseline that
                 Our World in Data provides (`excess_proj_all_ages`, `projected_deaths_since_2020_all_ages`)

usage: uv run fit_sensitivity_excess_baseline.py MAIN_SCRIPT PANEL_PARQUET OWID_EXCESS_CSV OUTDIR [variants...]
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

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


def load_main(path: str):
    spec = importlib.util.spec_from_file_location("fit_main", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def alternatives(owid_csv: str) -> pd.DataFrame:
    raw = pd.read_csv(owid_csv, parse_dates=["date"])
    raw = raw[raw.location.isin(LOC2ISO)].copy()
    raw["iso3"] = raw.location.map(LOC2ISO)
    raw["year"] = raw.date.dt.year
    # The 2015-2019 average is stored on the 2020-dated rows, one value per week or month.
    base = (raw[raw.year == 2020][["iso3", "time", "average_deaths_2015_2019_all_ages"]]
            .rename(columns={"average_deaths_2015_2019_all_ages": "avg_base"}))
    r = raw[raw.year.between(2020, 2022)].merge(base, on=["iso3", "time"], how="left")
    r["obs"] = r["deaths_since_2020_all_ages"]
    ok = r["avg_base"].notna()
    out = r.groupby(["iso3", "year"]).agg(
        original=("p_scores_all_ages", "mean"),
        sum_ex_proj=("excess_proj_all_ages", "sum"),
        sum_proj=("projected_deaths_since_2020_all_ages", "sum"),
    )
    g = r[ok].groupby(["iso3", "year"])
    out["annual_avg"] = 100 * (g["obs"].sum() - g["avg_base"].sum()) / g["avg_base"].sum()
    out["annual_proj"] = 100 * out["sum_ex_proj"] / out["sum_proj"]
    return out[["original", "annual_avg", "annual_proj"]].reset_index()


def fit(mod, panel: pd.DataFrame, alt: pd.DataFrame, variant: str, outdir: Path) -> dict:
    df = panel.copy()
    if "log_pop" not in df.columns:
        df["log_pop"] = np.log(df["population"])
    check = df.merge(alt, on=["iso3", "year"], how="inner")
    assert np.allclose(check["p_score_mean"], check["original"], atol=1e-6), "original exposure not reproduced"
    df = df.merge(alt[["iso3", "year", variant]], on=["iso3", "year"], how="left")
    df["p_score_mean"] = np.where(df["year"].between(2020, 2022), df[variant], df["p_score_mean"])
    df = df.drop(columns=[variant]).sort_values(["iso3", "year"]).set_index(["iso3", "year"])
    df["v2smpolsoc_lag1"] = df.groupby(level=0)["v2smpolsoc"].shift(1)
    df["p_score_mean_lag1"] = df.groupby(level=0)["p_score_mean"].shift(1)
    df["stringency_mean_lag1"] = df.groupby(level=0)["stringency_mean"].shift(1)
    needed = ["v2smpolsoc", "v2smpolsoc_lag1", "p_score_mean_lag1", "stringency_mean_lag1",
              *mod.COVARIATES, mod.REGION_COL]
    df = df.dropna(subset=needed).copy()

    model = mod.build_model(df)
    with model:
        idata = pm.sample(draws=2000, tune=2000, chains=4, target_accept=0.95,
                          random_seed=mod.SEED, return_inferencedata=True, progressbar=False)
    idata.to_netcdf(outdir / f"idata_excess_{variant}.nc")

    s = az.summary(idata, var_names=["phi", "beta_p", "beta_s", "gamma", "mu_a",
                                     "sigma_region", "sigma_country", "sigma_y"], hdi_prob=0.95)
    post = idata.posterior
    sd_lag = df["v2smpolsoc_lag1"].std(ddof=0)
    sd_y = df["v2smpolsoc"].std(ddof=0)

    def rev(name):  # outcome scored as polarization: exposure coefficients change sign
        x = -post[name].values.ravel()
        lo, hi = az.hdi(x, hdi_prob=0.95)
        return {"mean": float(x.mean()), "hdi": [float(lo), float(hi)],
                "hdi_in_sd": [float(lo / sd_y), float(hi / sd_y)],
                "p_gt0": float((x > 0).mean())}

    phi_native = post["phi"].values.ravel() / sd_lag
    lo, hi = az.hdi(phi_native, hdi_prob=0.95)
    res = {
        "variant": variant, "n_obs": int(len(df)),
        "n_countries": int(df.index.get_level_values(0).nunique()),
        "exposure_sd": float(df["p_score_mean_lag1"].std(ddof=0)),
        "exposure_mean": float(df["p_score_mean_lag1"].mean()),
        "sd_outcome": float(sd_y), "sd_lag": float(sd_lag),
        "phi_native": {"mean": float(phi_native.mean()), "hdi": [float(lo), float(hi)]},
        "beta_p": rev("beta_p"), "beta_s": rev("beta_s"),
        "max_rhat": float(s["r_hat"].max()), "min_ess_bulk": float(s["ess_bulk"].min()),
        "divergences": int(idata.sample_stats["diverging"].values.sum()),
    }
    (outdir / f"result_excess_{variant}.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    main_script, panel_path, owid_csv, outdir = sys.argv[1:5]
    variants = sys.argv[5:] or ["original", "annual_avg", "annual_proj"]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    mod = load_main(main_script)
    panel = pd.read_parquet(panel_path)
    alt = alternatives(owid_csv)
    alt.to_csv(outdir / "excess_alternatives.csv", index=False)
    for v in variants:
        res = fit(mod, panel, alt, v, outdir)
        print(json.dumps(res))


if __name__ == "__main__":
    main()
