# EIPSA: Did the COVID-19 Pandemic Polarize Societies?

Replication materials for the manuscript

> **Kawahara T, Fujiwara T.** *Did the COVID-19 pandemic polarize societies? Excess mortality, containment stringency, and societal polarization in 37 countries.*
> Manuscript under review (2026). The journal reference and DOI will be added here upon publication.

This repository contains the code and the analysis-ready data needed to reproduce the Bayesian hierarchical dynamic panel model, the seven sensitivity analyses, and the figures and tables of the manuscript and its Supporting Information.

---

## Study summary

We fit a Bayesian hierarchical dynamic panel model to a country-year panel of the 38 OECD member countries for 2019–2024.

- **Outcome: societal polarization.** The V-Dem indicator of polarization of society (`v2smpolsoc`, version 15). Country experts rate how far differences of opinion on major political issues lead to clashes of views. V-Dem scores the indicator so that higher values mean less polarization. The manuscript reverses its sign, so that higher values mean more polarization. The indicator does not measure trust or affective polarization.
- **Exposure 1: excess mortality.** The country-year mean of the weekly all-age excess mortality P-score (monthly for Costa Rica and Japan, which report deaths by month). The P-score is the percentage difference between observed deaths and the average number of deaths in the same week or month in 2015–2019. The data were compiled by Our World in Data from the Human Mortality Database and the World Mortality Dataset.
- **Exposure 2: stringency.** The country-year mean of the OxCGRT stringency index (0–100).
- **Covariates:** log population, urban population share, health expenditure as a share of GDP, and ethnic fractionalization.

Both exposures are measured in the year before the outcome. The model includes the previous year's polarization (persistence) and country intercepts that are partially pooled within United Nations sub-regions.

**Direction of the outcome.** The fitting scripts use `v2smpolsoc` in V-Dem's original direction. All priors on the coefficients and intercepts are centered on zero, so reversing the sign of the outcome and of its lag mirrors the posterior exactly. `scripts/recode_polarization.py` applies this to the saved posterior draws and writes every table in the reversed direction (persistence and standard deviations are unchanged, and the coefficients of the exposures and covariates change sign).

**Estimation sample.** 38 countries × 6 years = 228 source country-years, of which 111 enter the main model (37 countries, outcome years 2021–2023). All 2019 rows provide the first lagged outcome, 2020 rows are excluded because their lagged exposures refer to 2019, 2024 rows are excluded because OxCGRT ends in December 2022, and Türkiye is excluded because Our World in Data has no excess mortality series for it. The two-year lag model uses 96 country-years and the distributed lag model 74. See `scripts/interpretation_and_accounting.py`.

**Main results (outcome scored as societal polarization).** Polarization was highly persistent: 0.93 per year on the V-Dem scale (95% HDI 0.87 to 1.00), so a deviation would take about 10 years to halve. A one standard deviation higher excess mortality in the previous year was associated with −0.05 V-Dem points of polarization (95% HDI −0.13 to 0.04), and a one standard deviation higher stringency with 0.00 points (−0.07 to 0.06). The data exclude associations larger than about 0.1 standard deviations of polarization per standard deviation of exposure. Countries that were more polarized in 2019 had more stringent measures in 2020–2021 (r = 0.51, 95% CI 0.23 to 0.72), but this association was weaker and imprecise after adjustment for other country characteristics.

---

## Repository structure

```
EIPSA/
├── data/
│   ├── oecd_panel.parquet                        # Analysis-ready panel (primary pipeline)
│   ├── oecd_panel.csv                            # CSV copy
│   ├── EIPSA_OECD_panel_2019_2024.csv            # Extended panel (includes v2cacamps)
│   ├── vdem_oecd_nr.csv                          # Number of V-Dem experts per country-year (v2smpolsoc_nr)
│   └── raw/                                      # Source extracts (excess mortality, OxCGRT)
├── scripts/
│   ├── fit_main_model_correct.py                 # Main model (Table 2, Figure 1)
│   ├── fit_sensitivity_lag2.py                   # Two-year lags (Appendix B, Table S1)
│   ├── fit_sensitivity_interaction.py            # Effect modification (Appendix C, Table S2)
│   ├── fit_sensitivity_measurement_error.py      # Measurement error (Appendix E, Table S3)
│   ├── fit_sensitivity_alt_outcome.py            # Alternative outcome v2cacamps (Appendix F, Table S4)
│   ├── fit_sensitivity_distributed_lag.py        # Distributed lags (Appendix G, Table S5)
│   ├── fit_sensitivity_excess_baseline.py        # Excess mortality measures (Appendix K, Table S7)
│   ├── fit_sensitivity_min5_experts.py           # At least five V-Dem experts (Appendix K, Table S7)
│   ├── describe_for_revision.py                  # V-Dem scale, expert counts, excess mortality checks (Appendices D, K)
│   ├── interpretation_and_accounting.py          # Persistence on the V-Dem scale, half-life,
│   │                                             #   residual autocorrelation, sample accounting
│   ├── recode_polarization.py                    # All tables with the outcome scored as polarization
│   ├── make_figures_polarization.py              # Figures 1 and 2 of the manuscript
│   ├── 02_selection_effect.py                    # Earlier version of Figure 2 (V-Dem direction)
│   └── final_outputs.py                          # 95% HDI summary tables (V-Dem direction)
└── output/                                       # Created at run time (not tracked)
```

## Requirements

Python 3.12 or later with PyMC 5, ArviZ, pandas, NumPy, pyarrow, statsmodels and matplotlib.

```bash
git clone https://github.com/denovo2021/EIPSA.git
cd EIPSA
pip install -r requirements.txt
```

The two new scripts carry inline dependency metadata (PEP 723) and can also be run with `uv run`.

## Reproducing the analysis

```bash
# 1. Main model  ->  output/idata_main_correct.nc
python scripts/fit_main_model_correct.py

# 2. Sensitivity analyses (Appendices B, C, E, F, G)
python scripts/fit_sensitivity_lag2.py
python scripts/fit_sensitivity_interaction.py
python scripts/fit_sensitivity_measurement_error.py
python scripts/fit_sensitivity_alt_outcome.py
python scripts/fit_sensitivity_distributed_lag.py

# 2b. Sensitivity analyses 6 and 7 (Appendix K, Table S7)  ->  output/appendix_k/
uv run scripts/fit_sensitivity_excess_baseline.py scripts/fit_main_model_correct.py data/oecd_panel.parquet \
    data/raw/owid_excess_mortality.csv output/appendix_k
uv run scripts/fit_sensitivity_min5_experts.py scripts/fit_main_model_correct.py data/oecd_panel.parquet \
    data/vdem_oecd_nr.csv output/appendix_k
uv run scripts/describe_for_revision.py data/V-Dem-CY-Full+Others-v15.csv data/oecd_panel.csv \
    data/raw/owid_excess_mortality.csv output/appendix_k/describe_for_revision.json

# 3. Persistence on the V-Dem scale, residual autocorrelation, sample accounting
python scripts/interpretation_and_accounting.py

# 4. All tables with the outcome scored as societal polarization  ->  output/polarization/
uv run scripts/recode_polarization.py

# 5. Figures 1 and 2  ->  output/figures_polarization/
uv run scripts/make_figures_polarization.py --summary output/polarization/posterior_main_polarization.csv \
    --panel data/oecd_panel.parquet --outdir output/figures_polarization
```

**Sampler settings.** NUTS, 4 chains × 2,000 warm-up and 2,000 sampling iterations (3,000 warm-up for the measurement error model), target acceptance 0.95 (0.99 for the measurement error model), random seed 20260503. Convergence thresholds: rank-normalized split R-hat of 1.01 or less and bulk effective sample size above 400 for every parameter. Total run time is about 5–10 minutes on a laptop with 4 cores.

## Data sources

All data are publicly available. The analysis-ready panels in `data/` allow direct replication.

| Dataset | Used for | URL |
|---------|----------|-----|
| V-Dem version 15 (`v2smpolsoc`, `v2cacamps`, codelow/codehigh) | Outcome; alternative outcome; measurement error | https://www.v-dem.net/data/the-v-dem-dataset/ |
| Our World in Data excess mortality (Human Mortality Database and World Mortality Dataset) | Excess mortality (P-score) | https://ourworldindata.org/excess-mortality-covid |
| OxCGRT stringency index | Stringency | https://github.com/OxCGRT/covid-policy-dataset |
| EM-DAT | Historical epidemics (Supporting Information, Appendix I) | https://www.emdat.be/ |
| World Bank World Development Indicators (`SP.POP.TOTL`, `SP.URB.TOTL.IN.ZS`, `SH.XPD.CHEX.GD.ZS`, `NY.GDP.PCAP.PP.KD`, `EN.POP.DNST`; retrieved April 2026) | Population, urban share, health expenditure; GDP per capita and population density only in the adjusted models of Table S6 | https://datacatalog.worldbank.org/search/dataset/0037712/World-Development-Indicators |
| Alesina et al. (2003), *Fractionalization*, Journal of Economic Growth 8: 155–194 | Ethnic fractionalization (does not change over time) | https://doi.org/10.1023/A:1024471506938 |

Key variable: `p_score_mean` is the country-year mean of the weekly all-age excess mortality P-score (`p_scores_all_ages` in the Our World in Data file; monthly for Costa Rica and Japan), whose expected deaths are the 2015–2019 average for the same week or month. Earlier versions of this README described this measure as monthly, with expected deaths projected from pre-pandemic trends. That description was wrong. The data and the results did not change. (Earlier versions of this repository described a log-deaths-per-million variable, `covid_intensity`, from a superseded design. The fitted models use `p_score_mean` throughout.)

## Planned update

We plan to re-estimate the main and sensitivity models when V-Dem waves and mortality data after 2024 become available.

## Citation

> Kawahara T, Fujiwara T. Did the COVID-19 pandemic polarize societies? Excess mortality, containment stringency, and societal polarization in 37 countries. Manuscript under review (2026). The journal reference and DOI will be added upon publication.

## Contact and license

**Tomoki Kawahara**, Department of Public Health, Institute of Science Tokyo (kawahara.hlth@tmd.ac.jp).
Code: MIT License. Data products inherit the licenses of their upstream sources (V-Dem, Our World in Data, OxCGRT, EM-DAT).
