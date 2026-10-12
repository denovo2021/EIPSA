# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "arviz>=0.17,<0.23",
#   "xarray",
#   "netcdf4",
#   "h5netcdf",
#   "h5py",
#   "numpy",
#   "pandas",
#   "pyarrow",
#   "scipy",
#   "statsmodels",
# ]
# ///
"""Report every EIPSA result with the outcome scored as societal polarization.

The fitted models used V-Dem v2smpolsoc in its original direction (higher = less
polarization). All slope priors are Normal(0, s) and the intercept prior is
Normal(0, 2), so they are symmetric about zero. Reversing the outcome (and its lag)
therefore mirrors the posterior exactly:
  - persistence (phi), all standard deviations and the product terms with the
    (also reversed) 2019 baseline are unchanged;
  - exposure coefficients, covariate coefficients and intercepts change sign.
This script applies that transformation to the saved posterior draws, recomputes
the summaries (mean, SD, 95% HDI, bulk ESS, R-hat), checks the untransformed draws
against the published tables, and recomputes the descriptive and cross-sectional
results from the panel.

Run from the EIPSA folder after the fitting scripts (defaults follow the repository layout):
    uv run scripts/recode_polarization.py
Every input path can be given explicitly, for example for posteriors stored elsewhere:
    uv run recode_polarization.py --alt forJECH/Revise/new_sensitivity_analyses/idata_alt_outcome.nc ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HDI = 0.95
SD_YLAG = 1.3878971704701477   # SD of the lagged outcome in the estimation sample (interp.json)
SD_Y = 1.3557411638659862      # SD of the outcome in the estimation sample (interp.json)
SD_YLAG2 = 1.3519833487363728  # SD of the two-year lagged outcome (interp.json)


def summarize(post, names):
    rows = {}
    for nm in names:
        da = post[nm]
        extra = [d for d in da.dims if d not in ("chain", "draw")]
        if extra:
            for i in range(da.sizes[extra[0]]):
                sub = da.isel({extra[0]: i})
                lab = f"{nm}[{i}]"
                rows[lab] = _one(sub)
        else:
            rows[nm] = _one(da)
    return pd.DataFrame(rows).T


def _one(da):
    x = da.values  # chain x draw
    flat = x.reshape(-1)
    h = az.hdi(flat, hdi_prob=HDI)
    return {
        "mean": float(flat.mean()),
        "sd": float(flat.std(ddof=1)),
        "hdi_2.5%": float(h[0]),
        "hdi_97.5%": float(h[1]),
        "ess_bulk": float(az.ess(x, method="bulk")),
        "r_hat": float(az.rhat(x)),
    }


def flipped(post, flip):
    out = post.copy()
    for nm in flip:
        if nm in out:
            out[nm] = -out[nm]
    return out


def check_against(table_csv: Path, recomputed: pd.DataFrame, label: str, tol=0.0015):
    pub = pd.read_csv(table_csv, index_col=0)
    # published tables label gamma by covariate name; map by order
    rename = {}
    gam_pub = [i for i in pub.index if i.startswith("gamma")]
    for k, g in enumerate(gam_pub):
        rename[g] = f"gamma[{k}]"
    pub = pub.rename(index=rename)
    worst = 0.0
    for idx in recomputed.index:
        if idx not in pub.index:
            continue
        for col in ["mean", "hdi_2.5%", "hdi_97.5%"]:
            worst = max(worst, abs(pub.loc[idx, col] - recomputed.loc[idx, col]))
    status = "OK" if worst <= tol else "MISMATCH"
    print(f"[check] {label}: max |published - recomputed| = {worst:.4f} -> {status}")
    return worst


def model_block(path: Path, names, flip, label, published=None):
    idata = az.from_netcdf(path)
    post = idata.posterior
    orig = summarize(post, names)
    if published is not None:
        check_against(published, orig, label)
    new = summarize(flipped(post, flip), names)
    # sanity: flipped means/limits are exact negations
    for nm in new.index:
        base = nm.split("[")[0]
        if base in flip:
            assert abs(new.loc[nm, "mean"] + orig.loc[nm, "mean"]) < 1e-9
            assert abs(new.loc[nm, "hdi_2.5%"] + orig.loc[nm, "hdi_97.5%"]) < 1e-6, nm
    return idata, orig, new


def fisher_ci(r, n):
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    return float(np.tanh(z - 1.959964 * se)), float(np.tanh(z + 1.959964 * se))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", type=Path, default=Path("output/idata_main_correct.nc"))
    ap.add_argument("--lag2", type=Path, default=Path("output/idata_sensitivity_lag2.nc"))
    ap.add_argument("--interaction", type=Path, default=Path("output/idata_sensitivity_interaction.nc"))
    ap.add_argument("--alt", type=Path, default=Path("output/idata_sensitivity_altoutcome.nc"))
    ap.add_argument("--distlag", type=Path, default=Path("output/idata_sensitivity_distlag.nc"))
    ap.add_argument("--measerr", type=Path, default=Path("output/tables/posterior_summary_si_measerr_95hdi.csv"),
                    help="summary table of the measurement-error model (signs are reversed)")
    ap.add_argument("--pub-main", type=Path, default=Path("output/tables/posterior_summary_main_95hdi.csv"))
    ap.add_argument("--pub-lag2", type=Path, default=Path("output/tables/posterior_summary_si_lag2_95hdi.csv"))
    ap.add_argument("--pub-interaction", type=Path, default=Path("output/tables/posterior_summary_si_interaction_95hdi.csv"))
    ap.add_argument("--pub-alt", type=Path, default=Path("output/tables/posterior_summary_si_altoutcome_95hdi.csv"))
    ap.add_argument("--pub-distlag", type=Path, default=Path("output/tables/posterior_summary_si_distlag_95hdi.csv"))
    ap.add_argument("--panel", type=Path, default=Path("data/oecd_panel.parquet"))
    ap.add_argument("--out", type=Path, default=Path("output/polarization"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    OUT = a.out

    def pub(p):
        return p if p.exists() else None
    res = {"note": "Outcome scored as societal polarization = -v2smpolsoc (higher = more polarized)."}

    # ---------------- main model ----------------
    names = ["phi", "beta_p", "beta_s", "gamma", "mu_a", "sigma_region", "sigma_country", "sigma_y"]
    flip = ["beta_p", "beta_s", "gamma", "mu_a"]
    idata, orig, main = model_block(a.main, names, flip, "main", pub(a.pub_main))
    main.to_csv(OUT / "posterior_main_polarization.csv")
    phi = idata.posterior["phi"].values.reshape(-1)
    rho = phi / SD_YLAG
    rh = az.hdi(rho, hdi_prob=HDI)
    res["main"] = {
        "table": main.round(4).to_dict(orient="index"),
        "persistence_native": [float(rho.mean()), float(rh[0]), float(rh[1])],
        "p_persistence_lt1": float((rho < 1).mean()),
        "half_life_years": float(np.log(0.5) / np.log(rho.mean())),
        "beta_p_sd_units": [main.loc["beta_p", c] / SD_Y for c in ["mean", "hdi_2.5%", "hdi_97.5%"]],
        "beta_s_sd_units": [main.loc["beta_s", c] / SD_Y for c in ["mean", "hdi_2.5%", "hdi_97.5%"]],
    }

    # ---------------- two-year lag ----------------
    _, _, lag2 = model_block(a.lag2, names, flip, "lag2", pub(a.pub_lag2))
    lag2.to_csv(OUT / "posterior_lag2_polarization.csv")
    idl2 = az.from_netcdf(a.lag2)
    rho2 = idl2.posterior["phi"].values.reshape(-1) / SD_YLAG2
    r2h = az.hdi(rho2, hdi_prob=HDI)
    res["lag2"] = {"table": lag2.round(4).to_dict(orient="index"),
                   "persistence_native_2yr": [float(rho2.mean()), float(r2h[0]), float(r2h[1])]}

    # ---------------- effect modification ----------------
    names_i = ["phi", "beta_p", "beta_s", "delta_p", "delta_s", "gamma", "mu_a", "sigma_region", "sigma_country", "sigma_y"]
    idi, _, inter = model_block(a.interaction, names_i, flip, "interaction", pub(a.pub_interaction))
    inter.to_csv(OUT / "posterior_interaction_polarization.csv")
    dp = idi.posterior["delta_p"].values.reshape(-1)
    ds = idi.posterior["delta_s"].values.reshape(-1)
    res["interaction"] = {"table": inter.round(5).to_dict(orient="index"),
                          "p_delta_p_lt0": float((dp < 0).mean()), "p_delta_s_lt0": float((ds < 0).mean()),
                          "delta_p_hdi_upper_exact": float(az.hdi(dp, hdi_prob=HDI)[1])}

    # ---------------- alternative outcome (v2cacamps, now in its original direction) ----------------
    ida = az.from_netcdf(a.alt)
    names_a = [n for n in ["phi", "beta_p", "beta_s", "gamma", "mu_a", "sigma_region", "sigma_country", "sigma_y"] if n in ida.posterior]
    _, _, alt = model_block(a.alt, names_a, flip, "alt_outcome", pub(a.pub_alt))
    alt.to_csv(OUT / "posterior_alt_outcome_polarization.csv")
    res["alt_outcome"] = {"table": alt.round(4).to_dict(orient="index"),
                          "note": "outcome = v2cacamps in V-Dem's direction (higher = more polarized)"}

    # ---------------- distributed lag ----------------
    idd = az.from_netcdf(a.distlag)
    names_d = [n for n in ["phi1", "phi2", "beta_p1", "beta_p2", "beta_s1", "beta_s2", "gamma", "mu_a",
                           "sigma_region", "sigma_country", "sigma_y"] if n in idd.posterior]
    flip_d = ["beta_p1", "beta_p2", "beta_s1", "beta_s2", "gamma", "mu_a"]
    _, _, dl = model_block(a.distlag, names_d, flip_d, "distlag", pub(a.pub_distlag))
    p = idd.posterior
    sums = {}
    for lab, expr, sign in [("phi_sum", p["phi1"] + p["phi2"], 1),
                            ("beta_p_sum", p["beta_p1"] + p["beta_p2"], -1),
                            ("beta_s_sum", p["beta_s1"] + p["beta_s2"], -1)]:
        v = sign * expr.values.reshape(-1)
        h = az.hdi(v, hdi_prob=HDI)
        sums[lab] = [float(v.mean()), float(v.std(ddof=1)), float(h[0]), float(h[1])]
    dl.to_csv(OUT / "posterior_distlag_polarization.csv")
    res["distlag"] = {"table": dl.round(4).to_dict(orient="index"), "sums": sums}

    # ---------------- measurement error (summary only; posterior not saved) ----------------
    me = pd.read_csv(a.measerr, index_col=0)
    me_new = me.copy()
    for nm in ["beta_p", "beta_s"]:
        me_new.loc[nm, "mean"] = -me.loc[nm, "mean"]
        me_new.loc[nm, "hdi_2.5%"] = -me.loc[nm, "hdi_97.5%"]
        me_new.loc[nm, "hdi_97.5%"] = -me.loc[nm, "hdi_2.5%"]
    me_new.to_csv(OUT / "posterior_measerr_polarization.csv")
    res["measerr"] = {"table": me_new.round(4).to_dict(orient="index")}

    # ---------------- descriptives and cross-section ----------------
    panel = pd.read_parquet(a.panel)
    panel = panel[panel["iso3"] != "TUR"].copy()
    panel["pol"] = -panel["v2smpolsoc"]
    desc = {}
    for yr in range(2019, 2024):
        d = panel[panel.year == yr]
        desc[yr] = {"pol_mean": d.pol.mean(), "pol_sd": d.pol.std(ddof=1), "n": int(d.pol.notna().sum())}
    d19 = panel[panel.year == 2019].set_index("iso3")["pol"]
    w = panel.pivot(index="iso3", columns="year", values="pol")
    ch = w[[2020, 2021, 2022, 2023]].values - w[[2019, 2020, 2021, 2022]].values
    ch = ch.reshape(-1)
    ch = ch[~np.isnan(ch)]
    d1923 = (w[2023] - w[2019]).sort_values()
    res["descriptives"] = {
        "by_year": desc,
        "pol2019_min": [d19.idxmin(), float(d19.min())], "pol2019_max": [d19.idxmax(), float(d19.max())],
        "annual_change_sd": float(ch.std(ddof=1)), "n_changes": int(len(ch)),
        "n_abs_change_gt_0.5": int((np.abs(ch) > 0.5).sum()),
        "change_2019_2023_largest_increase": d1923.tail(3)[::-1].round(2).to_dict(),
        "change_2019_2023_largest_decrease": d1923.head(3).round(2).to_dict(),
    }
    s2021 = panel[panel.year.isin([2020, 2021])].groupby("iso3")["stringency_mean"].mean()
    cs = pd.concat([d19.rename("pol2019"), s2021.rename("str")], axis=1).dropna()
    r, pval = stats.pearsonr(cs.pol2019, cs.str)
    lo, hi = fisher_ci(r, len(cs))
    res["cross_section"] = {"n": int(len(cs)), "r": float(r), "r_ci": [lo, hi], "p": float(pval)}
    # Table S6: step-wise HC1 regressions with 2019 covariates
    c19 = panel[panel.year == 2019].set_index("iso3")
    X = pd.DataFrame(index=cs.index)
    X["pol2019"] = cs.pol2019
    X["log_pop"] = np.log(c19.loc[cs.index, "population"])
    X["urban_pct"] = c19.loc[cs.index, "urban_pct"]
    X["pop_density"] = c19.loc[cs.index, "pop_density"]
    X["log_gdp_pc"] = np.log(c19.loc[cs.index, "gdp_pc_ppp"])
    X["health_exp_gdp"] = c19.loc[cs.index, "health_exp_gdp"]
    X["ethnic_frac"] = c19.loc[cs.index, "ethnic_frac"]
    reg = pd.get_dummies(c19.loc[cs.index, "region"], drop_first=True, dtype=float)
    steps = [["pol2019"], ["log_pop", "urban_pct", "pop_density"], ["log_gdp_pc", "health_exp_gdp"], ["ethnic_frac"], ["REGION"]]
    cols, s6 = [], []
    for k, add in enumerate(steps, 1):
        if add == ["REGION"]:
            M = pd.concat([X[cols], reg], axis=1)
        else:
            cols = cols + add
            M = X[cols]
        fit = sm.OLS(cs.str, sm.add_constant(M)).fit(cov_type="HC1")
        ci = fit.conf_int().loc["pol2019"]
        s6.append({"model": k, "n_predictors": int(M.shape[1]), "coef": float(fit.params["pol2019"]),
                   "ci": [float(ci[0]), float(ci[1])]})
    res["table_s6"] = s6

    (OUT / "results_polarization.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ["descriptives", "cross_section", "table_s6"]}, indent=1, default=float))
    print("main:\n", main.round(3).to_string())
    print("lag2:\n", lag2.round(3).to_string())
    print("interaction:\n", inter.round(3).to_string())
    print("alt:\n", alt.round(3).to_string())
    print("distlag:\n", dl.round(3).to_string(), "\nsums:", sums)
    print("measerr:\n", me_new.round(3).to_string())
    print("main extras:", {k: res["main"][k] for k in ["persistence_native", "p_persistence_lt1", "half_life_years", "beta_p_sd_units", "beta_s_sd_units"]})
    print("lag2 native:", res["lag2"]["persistence_native_2yr"])
    print("interaction extras:", {k: res["interaction"][k] for k in ["p_delta_p_lt0", "p_delta_s_lt0", "delta_p_hdi_upper_exact"]})


if __name__ == "__main__":
    main()
