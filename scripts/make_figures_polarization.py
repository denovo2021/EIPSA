# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8", "numpy", "pandas", "pyarrow"]
# ///
"""Figures 1 and 2 of EIPSA with the outcome scored as societal polarization.

Run from the EIPSA folder:
    uv run scripts/make_figures_polarization.py --summary output/polarization/posterior_main_polarization.csv \
        --panel data/oecd_panel.parquet --outdir output/figures_polarization

Figure 1: posterior means and 95% HDIs for persistence and the two exposures (main model).
Figure 2: societal polarization in 2019 (V-Dem v2smpolsoc with its sign reversed) against mean
stringency in 2020-2021, 37 countries (Turkiye excluded, as in the model).
Each figure is written as PDF and EPS (vector), TIFF (600 dpi) and PNG (300 dpi).
Arial is used when installed; otherwise an Arial-compatible font.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

MM = 1 / 25.4
INK = "#222222"
POINT = "#1f4e79"
BAND = "#d9d9d9"
MINUS = "−"


def set_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    fam = "DejaVu Sans"
    for cand in ["Arial", "Helvetica", "Liberation Sans", "Arimo"]:
        if cand in names:
            fam = cand
            break
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [fam], "mathtext.fontset": "custom",
        "mathtext.rm": fam, "mathtext.it": f"{fam}:italic", "mathtext.cal": fam, "font.size": 8.5,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })
    return fam


def save(fig, outdir: Path, stem: str):
    for ext in ["pdf", "eps"]:
        fig.savefig(outdir / f"{stem}.{ext}", bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.tif", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(outdir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure1(summary_csv: Path, outdir: Path):
    s = pd.read_csv(summary_csv, index_col=0)
    rows = [("phi", r"Persistence ($\varphi$)"), ("beta_p", r"Excess mortality ($\beta_p$)"),
            ("beta_s", r"Stringency ($\beta_s$)")]
    fig, ax = plt.subplots(figsize=(150 * MM, 52 * MM))
    for i, (k, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([s.loc[k, "hdi_2.5%"], s.loc[k, "hdi_97.5%"]], [y, y], color=POINT, lw=2, solid_capstyle="round")
        ax.plot(s.loc[k, "mean"], y, "o", color=POINT, ms=5)
    ax.axvline(0, color=INK, lw=0.8, ls=(0, (4, 3)))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Posterior mean and 95% highest density interval (V-Dem points per standard deviation)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, outdir, "Figure1")


def figure2(panel: Path, outdir: Path):
    p = pd.read_parquet(panel) if panel.suffix == ".parquet" else pd.read_csv(panel)
    p = p[p["iso3"] != "TUR"]
    x = -p[p["year"] == 2019].set_index("iso3")["v2smpolsoc"]
    y = p[p["year"].isin([2020, 2021])].groupby("iso3")["stringency_mean"].mean()
    d = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    n = len(d)
    r = np.corrcoef(d.x, d.y)[0, 1]
    X = np.column_stack([np.ones(n), d.x])
    beta, *_ = np.linalg.lstsq(X, d.y, rcond=None)
    resid = d.y - X @ beta
    s2 = resid @ resid / (n - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    gx = np.linspace(d.x.min() - 0.1, d.x.max() + 0.1, 200)
    G = np.column_stack([np.ones_like(gx), gx])
    fit = G @ beta
    se = np.sqrt(np.einsum("ij,jk,ik->i", G, cov, G))
    t975 = 2.030  # t quantile, 35 degrees of freedom
    fig, ax = plt.subplots(figsize=(150 * MM, 110 * MM))
    ax.fill_between(gx, fit - t975 * se, fit + t975 * se, color=BAND, lw=0, zorder=1)
    ax.plot(gx, fit, color=INK, lw=1.2, zorder=2)
    ax.scatter(d.x, d.y, s=18, color=POINT, zorder=3, edgecolor="white", linewidth=0.5)
    # label placement (offset in points, horizontal alignment) where the default collides with a neighbour
    nudge = {"DNK": (-3, 2, "right"), "CZE": (-3, 2, "right"), "ESP": (3, -8, "left"),
             "SVN": (-3, -8, "right")}
    for iso, row in d.iterrows():
        dx, dy, ha = nudge.get(iso, (3, 3, "left"))
        ax.annotate(iso, (row.x, row.y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    fontsize=6.5, color=INK, zorder=4)
    ax.set_xlabel("Societal polarization in 2019 (V-Dem, sign reversed; higher values mean more polarization)")
    ax.set_ylabel("Mean stringency index, 2020–2021 (OxCGRT, 0–100)")
    ax.text(0.02, 0.96, f"r = {r:.2f}, n = {n}".replace("-", MINUS), transform=ax.transAxes, fontsize=8,
            color=INK, va="top")
    save(fig, outdir, "Figure2")
    return r, n, beta[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    fam = set_font()
    figure1(a.summary, a.outdir)
    r, n, slope = figure2(a.panel, a.outdir)
    print(f"font: {fam}; Figure 2 r = {r:.3f}, n = {n}, slope = {slope:.3f}; files written to {a.outdir}")


if __name__ == "__main__":
    main()
