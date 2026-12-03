# Beyond distance: kilometre-effort in trail racing

**Mathis Kahn — Advanced Mathematics, Vrije Universiteit Brussel, 2026–2027**

**Website:** [https://mtskhn.github.io/advanced-math-trail-running/](https://mtskhn.github.io/advanced-math-trail-running/)

## Research question

How accurately does the kilometre-effort metric represent the difficulty of trail races?

The standard metric is K = D + H/100, where D is course distance in kilometres and H is positive elevation gain in metres. Here, difficulty is operationally defined as average finishing time in hours for a race edition. The aim is to evaluate this proxy, not to predict an individual runner's time or establish a physiological equivalence.

## Data and provenance

The single dataset is **UTMB world race data**, compiled by Maarten Poirot from the UTMB Index website.

- [Creator's source description and download](https://www.maartenpoirot.com/utmb-world/)
- [CSV download](https://www.maartenpoirot.com/utmb_sheet.csv)
- [Kaggle dataset](https://www.kaggle.com/datasets/mgpoirot/utmb-world-race-daa)
- [ITRA press dossier (2018), section 2.1](https://itra.run/Files/News/PressReleases/DP_ITRA_2018_EN.pdf#page=14), for the conventional kilometre-effort definition.

The analysed snapshot was supplied as `utmb_sheet.xlsx` with CSV text in a single column. Parsing the CSV fields restores all 13 columns and 38,460 observations without changing the field values. The equivalent reconstructed CSV was checked against every field of that Excel file. The creator's page describes a slightly different published collection (38,461 editions, 2014–2025); the figures in this project refer only to the actual analysed snapshot (2014–2024). The raw data are not republished here because redistribution permission was not confirmed.

The observations are race editions (Race UID and year), not individual runners. The main variables are Distance (km), Elevation Gain (m), Mean Finish Time (hours), N Participants, N DNF, year and Race UID. The source excludes DNFs from mean finishing time.

### Cleaning

- Parse the data and convert relevant fields to numeric values.
- Require complete, finite measurements, positive distance and time, nonnegative elevation gain and DNF count, and at least 10 finishers (participants minus DNFs).
- Restrict distances to 10–200 km inclusive.
- Remove exact duplicates and conflicting race UID/year records if present; none were removed at that step.

| Stage | Race editions |
| --- | ---: |
| Input | 38,460 |
| Complete | 38,460 |
| Valid | 36,707 |
| Within scope and retained | 35,779 |

The retained data include 14,321 distinct Race UIDs. The median time per distance kilometre is approximately 9.55 minutes, used as a unit sanity check.

## Mathematical approach and analyses

For an explanatory variable x, ordinary least squares fits T_hat = a + b*x by minimising the sum of squared residuals. The target T is mean finishing time in hours. Each edition has equal weight.

The held-out split is grouped by Race UID, with random seed 42 and 20% of unique groups assigned to test. No Race UID appears in both sets. Training: 28,601 editions (11,456 UIDs). Test: 7,178 editions (2,865 UIDs).

### Analysis 1 — Distance versus standard kilometre-effort

Compare two linear regressions using x = D and x = D + H/100, respectively. Fit both on the same training observations and evaluate on the same test observations.

| Metric | Distance only | Standard kilometre-effort |
| --- | ---: | ---: |
| Training Pearson r | 0.9384 | 0.9615 |
| Test MAE (h) | 1.7760 | 1.4257 |
| Test RMSE (h) | 2.7288 | 2.1804 |
| Test R² | 0.8686 | 0.9161 |

MAE is the mean absolute difference between observed and predicted times. RMSE gives greater weight to large errors, and R² compares squared error against a baseline using the test mean.

Adding elevation reduces test MAE by approximately **19.7%**, or 21 minutes on average. This is a relative reduction in aggregate prediction error, not a guarantee of accuracy for each race. The MAE of 1.4257 hours is not a prediction interval or a universal error for all distances.

[Figure 1 — Model comparison (PDF)](results/figures/01_model_comparison.pdf)

### Analysis 2 — Calibration of the elevation coefficient

Replace 100 with c in K = D + H/c, with c > 0. Evaluate 76 candidates from 25 to 400 m/km (step 5). For each candidate, fit a regression within five grouped cross-validation folds on the training data only. Minimise the pooled absolute validation error over all validation observations.

The minimum validation MAE is **1.4091903 hours at c = 100 m/km**. Since the selected coefficient equals the conventional one, the calibrated and standard models are identical on the held-out test set.

The fitted standard model is approximately T_hat = -1.8484 + 0.14586*(D + H/100), in hours.

[Figure 2 — Coefficient calibration (PDF)](results/figures/02_coefficient_calibration.pdf) | [Complete coefficient grid](results/coefficient_search.csv)

## Main findings and limitations

For the examined sample, the standard kilometre-effort metric predicts average finishing times better than distance alone. No alternative coefficient on the tested grid improves the training cross-validation MAE. This supports the conventional coefficient as a useful, simple proxy for time demand.

It does not establish a universal conversion between climbing and flat running or a causal relationship. Terrain, downhill running, altitude, weather, participant ability and non-finisher selection may affect the observed average. The linear model can also predict negative times at very low kilometre-effort values (19 of 7,178 test editions for the standard model). No prediction was clipped or excluded on that basis. The overall MAE cannot establish accuracy for separate race-distance categories. The finite grid and single grouped split do not establish an exact universal optimum or its uncertainty.

## Reproducing the analyses

Python 3.13.5 was used with the package versions in `requirements.txt`. From a terminal, clone the repository or download it as a ZIP and open its directory:

```bash
git clone https://github.com/Mtskhn/advanced-math-trail-running.git
cd advanced-math-trail-running
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
```

Download `utmb_sheet.csv` from the creator's page or Kaggle and place it in `data/utmb_sheet.csv`. Alternatively, the script can download the CSV from the creator's URL when the default input path is missing. To use the original one-column Excel export instead, save it as `data/utmb_sheet.xlsx` and use the Excel command below. Verify that distances are in kilometres and numeric finish times are in hours.

The source may have changed since the analysed snapshot. The expected input fingerprints (SHA-256) are:

| Input | SHA-256 |
| --- | --- |
| Original Excel snapshot | `f2fedfec51074d29eb4923569a8e041005f7eb71c89d90edfb7bcd77a7d96618` |
| Equivalent reconstructed CSV | `b1a3e2b8a9a44165e29fc5b42f6c201dc5663207e6e7d1ac7e5916bb91e1e432` |

On macOS, use `shasum -a 256 data/utmb_sheet.csv` to check the file. A different hash can arise from changed line endings or formatting as well as changed data; compare the row counts and numerical outputs before assuming exact equivalence. If the original snapshot is needed, contact the project author rather than silently treating a newer dataset as identical.

Run either of the following commands, saving outputs separately from the committed results:

```bash
python analysis.py --csv data/utmb_sheet.csv --time-unit hours --distance-unit km --output reproduced
# OR, with the original Excel input already present:
python analysis.py --csv data/utmb_sheet.xlsx --time-unit hours --distance-unit km --output reproduced_excel
```

The script generates a JSON report, the coefficient-search CSV, and both figures as PDF and PNG. The numerical model and validation results should match the committed report for the same parsed data and software versions, up to floating-point rounding. Input metadata and file hashes can differ by format, and regenerated PDFs can differ in metadata such as creation time.

To regenerate the figures alone from the committed numerical outputs, first copy the results into a separate directory:

```bash
cp -R results reproduced_figures
python plot_results.py reproduced_figures
```

The website uses inline SVG representations of the committed numerical values, with links to the Python-generated PDFs. Open `index.html` in a browser to view it locally.

## Repository structure

```text
advanced-math-trail-running/
├── README.md                         # Question, data, methods, findings, reproduction
├── analysis.py                       # Data preparation and both analyses
├── plot_results.py                   # Python figure generation
├── requirements.txt                  # Pinned Python package versions
├── .gitignore                        # Excludes local data and environment
├── index.html                        # Public research website
└── results/
    ├── results.json                  # Cleaning audit and model results
    ├── coefficient_search.csv        # All 76 validation scores
    └── figures/
        ├── 01_model_comparison.pdf
        └── 02_coefficient_calibration.pdf
```

The [commit history](https://github.com/Mtskhn/advanced-math-trail-running/commits/main/) documents the project stages.
