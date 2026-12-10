# Code and derived data for RSPA-2026-0776 (revised, December 2026)

Rogers DP, Jayawardena S, Wijemannage A, Fernando T, Fleming G, Grimes D, Hemachandra T, Seed A. *Bayesian Decision Theory for Multi-Sector Early Warning Systems: A Reanalysis of Tropical Cyclone Ditwah.* Proceedings of the Royal Society A (manuscript RSPA-2026-0776, revised December 2026; doi:10.1098/rspa.2026.0776).

Repository: https://github.com/Penrheol/bayesiandecisiontheory
Archived version: Zenodo, https://doi.org/10.5281/zenodo.25052053 (version 3 of the record https://doi.org/10.5281/zenodo.21642187, which also holds the preprint)

This package supersedes `ditwah_v103_zenodo_data_package.zip` (July 2026), which held only the Table S3 (formerly Table 4) code. It contains every script needed to recompute the tables and figures of the revised paper and its Electronic Supplementary Material (ESM), the small derived outputs those scripts wrote, and the download scripts for the public input data.

## Layout

- `code/` — 43 Python modules: the scripts listed below and every local module they import.
- `data/` — ensemble member totals for the four cyclones (see Data).
- `derived/` — small outputs written by the scripts (text logs, CSV, JSON), for checking a re-run.
- `README.md` — this file.
- `LICENSE` — MIT licence for the code; `LICENSE-DATA.md` — CC BY 4.0 for `data/` and `derived/`.

## Paper items and the scripts that produce them

Run every script from the folder that holds `code/` and the input data (paths in the scripts are relative to that folder).

| Paper item | Script | Output kept in `derived/` |
|---|---|---|
| Table 1 (single-threshold rule vs Bayes-optimal argmin) | `verify_table1.py` | — |
| Figures 1a–1c | `build_figure_diagonal_print.py` (uses `build_figure_diagonal_multi_district.py`) | — |
| Figure 2 | `build_figure2_vt_v2.py` (legend labels corrected; otherwise as `build_figure2_vt.py`) | — |
| Figure 3 (Ratnapura) | `build_figure3_ratnapura_v4.py` (reads `fig_data.json`; V(t) from `compute_vt_table4.py`) | `fig_data.json` |
| Table 3, Section 4.6 (Brier decomposition, relative economic value, event bootstrap) | `verification_reliability_value.py` | `verification_reliability_value_v1.txt` |
| Table 4 (static and dynamic disaster-management Tier 3 value; β) | `tier3_value_check_v2.py` | `tier3_value_check_v2.txt` |
| Table 5 (survey respondents' own thresholds) | `tier3_survey_users.py` | `tier3_survey_users_v1.csv` |
| Section 4.6 / 5.5 Tier 3 first-crossing checks | `tier3_gate_check.py`, `reconcile_tier3_realtime_rules.py` | `tier3_gate_check_v1.txt` |
| ESM Table S1, Section S1.2 (p* = C/L from the survey) | `elicitation_survey_pstar_v2.py` (data in `elicitation_survey_pstar.py`) | — |
| ESM Figure S1 | `build_figure3_trincomalee_calibration.py` | — |
| ESM Figure S2 | `build_figure4_ne_coast.py` | — |
| ESM Figure S3 | `build_figure6_cml.py` | — |
| ESM Figure S4 | `build_figure7_24h.py`, `ditwah_verification_24h.py` | `ditwah_verification_24h_results.md` |
| ESM Figure S5 | `build_figure_s5_reliability_value.py` | — |
| ESM Table S3 (V(t) at landfall) | `compute_vt_table4.py` | — |
| ESM Table S4 (mean advance warning by tier) | `ditwah_cal_trajectory_v2.py` | — |
| ESM Section S9 (sensitivity) | `ditwah_beta_gamma_sensitivity.py`, `cal_smoothed_sweep.py`, `cl_sensitivity_sweep_multievent_v4.py` | — |

Calibration (CAL) used throughout: isotonic regression on lead-tapered smoothed ensemble fractions (w_max = 7), PAVA projection across categories, leave-one-event-out over TC Ditwah (2025), Mandous (2022), Burevi (2020) and Gaja (2018). Core modules: `cal_smoothed.py`, `four_event_cal_vs_ens.py`, `four_category_calibration.py`, `cal_smoothed_sweep.py`.

`tier3_survey_users.py` writes `tier3_survey_users_v2.csv`. It was re-run on 10 December 2026 and reproduces every number in `tier3_survey_users_v1.csv` (Table 5) exactly; only the respondent labels differ (sector and role in full).

## Data

### Included

`data/event_data_cache_open.pkl` (Python pickle, 16 MB): for every district, target date and lead, the 51 ECMWF ensemble member 72-h totals for TC Ditwah (November 2025), Mandous, Burevi and Gaja, with the observed totals for the three earlier cyclones (ERA5-Land, bias-corrected as in Section 4.5). The Ditwah observed totals are removed (`observed_mm = None`) because they come from the Dialog/NBRI blended product, which cannot be redistributed. To use it, copy it next to the code as `event_data_cache.pkl`. Everything that does not verify against Ditwah observations can then be recomputed, including the calibration fitted on the three earlier cyclones and the calibrated Ditwah probabilities. Contains ECMWF data, licensed under CC BY 4.0: ECMWF Real-time Catalogue (Ditwah) and TIGGE (earlier cyclones). This work is based on TIGGE data. TIGGE (The International Grand Global Ensemble) is an initiative of the World Weather Research Programme (WWRP).

### Not included (open, download with the scripts)

| Input | Source | How to obtain |
|---|---|---|
| ECMWF operational ensemble, November 2025, 0.1°, control + 50 members | ECMWF Real-time Catalogue, CC BY 4.0 | see `ditwah_data_ingestion.py` |
| ECMWF ensemble from TIGGE: Gaja, Burevi, Mandous | ECMWF Data Store, `tigge-forecasts` (doi:10.21957/8511726f), CC BY 4.0 | `download_tigge_events.py` (personal token in `~/.cdsapirc`) |
| ERA5-Land hourly precipitation (doi:10.24381/cds.e2161bac) | Copernicus Climate Data Store | `download_era5land_events.py`, `download_era5land_october2025.py` |
| Surface rain gauges | NOAA Global Surface Summary of the Day (GSOD) | NOAA NCEI |
| Sri Lanka district boundaries | geoBoundaries, LKA ADM2 | URL in `district_grid_mapping.py` |

### Not included (restricted)

The November 2025 blended rainfall product ("blend60") combines Dialog Axiata commercial microwave link data with National Building Research Institute rain gauges used for its calibration (ESM Section S7.1). The Dialog data cannot be redistributed. Enquiries: Tharusha Wanigasekera, Dialog Axiata Ltd. (Tharusha.Wanigasekera@dialog.lk).

## Licence

Code (`code/`): MIT (see `LICENSE`). Data and outputs (`data/`, `derived/`): CC BY 4.0 (see `LICENSE-DATA.md`), with the ECMWF and Copernicus attributions given there.

## Python packages

numpy, scipy, scikit-learn, matplotlib, pillow, netCDF4, shapely; cdsapi for the download scripts.
