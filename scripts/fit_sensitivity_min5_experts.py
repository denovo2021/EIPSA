# /// script
# requires-python = ">=3.11"
# dependencies = ["pymc>=5.10,<6", "arviz>=0.17,<1", "pandas", "numpy", "pyarrow"]
# ///
"""Sensitivity analysis for the number of V-Dem country experts (WMHP revision, Reviewer 2).

V-Dem advises that analyses rest primarily on country-years rated by five or more experts
(V-Dem Codebook v15, "Number of Coders per Country, Variable and Year"). This script refits
the main model, unchanged, after excluding observations whose outcome or lagged outcome was
rated by fewer than five experts (v2smpolsoc_nr < 5).

usage: uv run fit_sensitivity_min5_experts.py MAIN_SCRIPT PANEL_PARQUET VDEM_NR_CSV OUTDIR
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


def main() -> None:
    main_script, panel_path, nr_csv, outdir = sys.argv[1:5]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("fit_main", main_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    nr = (pd.read_csv(nr_csv).rename(columns={"country_text_id": "iso3"})
          [["iso3", "year", "v2smpolsoc_nr"]])
    df = pd.read_parquet(panel_path).merge(nr, on=["iso3", "year"], how="left")
    if "log_pop" not in df.columns:
        df["log_pop"] = np.log(df["population"])
    df = df.sort_values(["iso3", "year"]).set_index(["iso3", "year"])
    df["v2smpolsoc_lag1"] = df.groupby(level=0)["v2smpolsoc"].shift(1)
    df["nr_lag1"] = df.groupby(level=0)["v2smpolsoc_nr"].shift(1)
    df["p_score_mean_lag1"] = df.groupby(level=0)["p_score_mean"].shift(1)
    df["stringency_mean_lag1"] = df.groupby(level=0)["stringency_mean"].shift(1)
    needed = ["v2smpolsoc", "v2smpolsoc_lag1", "p_score_mean_lag1", "stringency_mean_lag1",
              *mod.COVARIATES, mod.REGION_COL]
    df = df.dropna(subset=needed).copy()
    n_all = len(df)
    drop = (df["v2smpolsoc_nr"] < 5) | (df["nr_lag1"] < 5)
    dropped = sorted({f"{i}-{y}" for i, y in df.index[drop]})
    df = df[~drop].copy()

    model = mod.build_model(df)
    with model:
        idata = pm.sample(draws=2000, tune=2000, chains=4, target_accept=0.95,
                          random_seed=mod.SEED, return_inferencedata=True, progressbar=False)
    idata.to_netcdf(outdir / "idata_min5_experts.nc")
    s = az.summary(idata, var_names=["phi", "beta_p", "beta_s", "gamma", "mu_a",
                                     "sigma_region", "sigma_country", "sigma_y"], hdi_prob=0.95)
    post = idata.posterior
    sd_lag = df["v2smpolsoc_lag1"].std(ddof=0)
    sd_y = df["v2smpolsoc"].std(ddof=0)

    def rev(name):
        x = -post[name].values.ravel()
        lo, hi = az.hdi(x, hdi_prob=0.95)
        return {"mean": float(x.mean()), "hdi": [float(lo), float(hi)],
                "hdi_in_sd": [float(lo / sd_y), float(hi / sd_y)]}

    phi_native = post["phi"].values.ravel() / sd_lag
    lo, hi = az.hdi(phi_native, hdi_prob=0.95)
    res = {
        "variant": "min5_experts", "n_obs_before": int(n_all), "n_obs": int(len(df)),
        "n_countries": int(df.index.get_level_values(0).nunique()), "dropped": dropped,
        "phi_native": {"mean": float(phi_native.mean()), "hdi": [float(lo), float(hi)]},
        "beta_p": rev("beta_p"), "beta_s": rev("beta_s"), "sd_outcome": float(sd_y),
        "max_rhat": float(s["r_hat"].max()), "min_ess_bulk": float(s["ess_bulk"].min()),
        "divergences": int(idata.sample_stats["diverging"].values.sum()),
    }
    (outdir / "result_min5_experts.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
