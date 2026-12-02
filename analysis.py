"""Advanced Mathematics | Kilometre-effort in trail races.

Run: python analysis.py --csv data/utmb_sheet.csv --time-unit hours
Verify the source units before running; use --time-unit seconds or minutes
if the CSV stores numeric times in those units. HH:MM:SS is parsed directly.
If no CSV is present, the original public source is downloaded.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

SOURCE = "https://www.maartenpoirot.com/utmb_sheet.csv"
SEED = 42


def normalized(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def column(frame, *aliases):
    names = {normalized(c): c for c in frame.columns}
    for alias in aliases:
        if normalized(alias) in names:
            return frame[names[normalized(alias)]]
    raise ValueError(f"Missing column {aliases}; available: {list(frame.columns)}")


def finish_hours(series, unit):
    numeric = pd.to_numeric(series, errors="coerce")
    factors = {"hours": 1, "minutes": 60, "seconds": 3600}
    out = numeric / factors[unit]
    text = series.astype(str).str.strip()
    clock = text.str.fullmatch(r"\d+:\d{2}:\d{2}(?:\.\d+)?")
    if clock.any():
        parts = text[clock].str.split(":", expand=True).astype(float)
        out.loc[clock] = parts[0] + parts[1] / 60 + parts[2] / 3600
    return out


def load_data(path, time_unit, distance_unit):
    if path.suffix.lower() == ".xlsx":
        raw = pd.read_excel(path)
        if raw.shape[1] == 1:
            rows = list(csv.reader([str(raw.columns[0]), *raw.iloc[:, 0].astype(str)]))
            if any(len(r) != len(rows[0]) for r in rows):
                raise ValueError("Malformed CSV rows in Excel import")
            raw = pd.DataFrame(rows[1:], columns=rows[0])
    else:
        raw = pd.read_csv(path, low_memory=False)
    frame = pd.DataFrame({
        "race": pd.to_numeric(column(raw, "Race UID", "race_id", "raceuid"), errors="coerce"),
        "year": pd.to_numeric(column(raw, "year"), errors="coerce"),
        "distance": pd.to_numeric(column(raw, "Distance", "distance_km"), errors="coerce"),
        "gain": pd.to_numeric(column(raw, "Elevation Gain", "elevation_gain_m", "elevation", "elevationgain"), errors="coerce"),
        "hours": finish_hours(column(raw, "Mean Finish Time", "mean_finish_time_hours", "mean_time"), time_unit),
        "participants": pd.to_numeric(column(raw, "N Participants", "participants"), errors="coerce"),
        "dnf": pd.to_numeric(column(raw, "N DNF", "dnf"), errors="coerce"),
    })
    if distance_unit == "metres":
        frame["distance"] /= 1000
    frame["finishers"] = frame["participants"] - frame["dnf"]
    # One row per race edition. Exclude incomplete records and invalid values.
    before = len(frame)
    frame = frame.dropna().copy()
    complete = len(frame)
    valid = (
        np.isfinite(frame.select_dtypes(include="number")).all(axis=1)
        & frame["distance"].gt(0) & frame["gain"].ge(0)
        & frame["hours"].gt(0) & frame["dnf"].ge(0)
        & frame["finishers"].ge(10)
    )
    frame = frame.loc[valid].copy()
    valid_count = len(frame)
    # Restrict the scope to conventional single-stage distance ranges;
    # distance alone does not establish that a race is single-stage.
    frame = frame.loc[frame["distance"].between(10, 200)].copy()
    in_scope = len(frame)
    frame = frame.drop_duplicates()
    duplicates = in_scope - len(frame)
    # Do not silently choose one of two conflicting records for the same edition.
    conflict = frame.duplicated(["race", "year"], keep=False)
    conflicting = int(conflict.sum())
    frame = frame.loc[~conflict].reset_index(drop=True)
    if len(frame) < 30 or frame["race"].nunique() < 10:
        raise ValueError("Too few valid races for grouped model evaluation.")
    pace = frame["hours"] / frame["distance"] * 60
    # Unit sanity check, not an outcome-based exclusion of individual races.
    if not 3 <= pace.median() <= 60:
        raise ValueError("Implausible median minutes/km; verify distance and time units.")
    audit = dict(raw_rows=before, complete_rows=complete, valid_rows=valid_count,
                 distance_scope_rows=in_scope, exact_duplicate_rows_removed=duplicates,
                 conflicting_rows=conflicting, first_year=int(frame["year"].min()),
                 last_year=int(frame["year"].max()),
                 retained_rows=len(frame), unique_races=int(frame["race"].nunique()),
                 median_minutes_per_km=float(pace.median()),
                 columns=list(raw.columns))
    return frame, audit


def effort(frame, c):
    return frame["distance"].to_numpy() + frame["gain"].to_numpy() / c


def fit(x, y):
    # Ordinary least squares: y = intercept + slope*x.
    design = np.column_stack((np.ones(len(x)), x))
    intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(intercept), float(slope)


def predict(x, coefficients):
    intercept, slope = coefficients
    return intercept + slope * x


def scores(y, pred):
    errors = y - pred
    total = np.sum((y - y.mean()) ** 2)
    return dict(mae_hours=float(np.mean(np.abs(errors))),
                rmse_hours=float(np.sqrt(np.mean(errors**2))),
                r2=float(1 - np.sum(errors**2) / total) if total > 0 else None)


def save_figure(fig, folder, name):
    fig.savefig(folder / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(folder / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(frame, audit, output, digest):
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    y = frame["hours"].to_numpy()
    groups = frame["race"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = next(splitter.split(frame, y, groups))
    assert not set(groups[train]).intersection(groups[test])

    # Analysis 1: baseline distance vs the conventional 100 m coefficient.
    # Analysis 2: choose the coefficient using grouped CV on training races only.
    grid = np.arange(25, 401, 5, dtype=float)
    folds = list(GroupKFold(n_splits=5).split(frame.iloc[train], y[train], groups[train]))
    cv_mae = []
    for c in grid:
        x = effort(frame, c)
        absolute_errors = []
        for a, b in folds:
            a, b = train[a], train[b]
            model = fit(x[a], y[a])
            absolute_errors.extend(np.abs(y[b] - predict(x[b], model)))
        cv_mae.append(float(np.mean(absolute_errors)))
    best = float(grid[int(np.argmin(cv_mae))])

    features = {"distance_only": frame["distance"].to_numpy(),
                "standard_effort": effort(frame, 100),
                "calibrated_effort": effort(frame, best)}
    metrics, predictions = {}, {}
    for name, x in features.items():
        coefs = fit(x[train], y[train])
        p = predict(x[test], coefs)
        predictions[name] = p
        metrics[name] = dict(
            intercept_hours=coefs[0], slope_hours_per_km=coefs[1],
            training_pearson_r=float(np.corrcoef(x[train], y[train])[0, 1]),
            **scores(y[test], p))
    report = dict(source=SOURCE, source_sha256=digest, cleaning=audit,
                  train_rows=len(train), test_rows=len(test),
                  train_races=int(len(set(groups[train]))),
                  test_races=int(len(set(groups[test]))),
                  selected_c_m_per_km=best,
                  coefficient_on_grid_boundary=bool(best in (grid[0], grid[-1])),
                  cv_mae_standard_hours=cv_mae[list(grid).index(100)],
                  cv_mae_best_hours=min(cv_mae), models=metrics)
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame({"c_metres_per_km": grid, "cv_mae_hours": cv_mae}).to_csv(
        output / "coefficient_search.csv", index=False)

    # Each point is a race edition; the target is average finisher time.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharex=True, sharey=True)
    limit = max(float(y[test].max()), *(float(predictions[k].max()) for k in
                ("distance_only", "standard_effort")))
    lower = min(0, *(float(predictions[k].min()) for k in
                ("distance_only", "standard_effort")))
    for ax, key, label in zip(axes, ("distance_only", "standard_effort"),
                              ("Distance only", "Standard kilometre-effort")):
        ax.scatter(y[test], predictions[key], s=9, alpha=0.18, rasterized=True)
        ax.plot([lower, limit], [lower, limit], "--", linewidth=1)
        ax.set_title(f"{label}\nMAE = {metrics[key]['mae_hours']:.2f} h")
        ax.set_xlabel("Observed mean finish time (h)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Predicted mean finish time (h)")
    fig.suptitle("Analysis 1 | Predictions on unseen race groups")
    fig.tight_layout()
    save_figure(fig, figures, "01_model_comparison")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(grid, cv_mae, linewidth=2)
    ax.axvline(100, linestyle="--", label="Standard: 100 m/km")
    ax.axvline(best, linestyle=":", label=f"Selected: {best:g} m/km")
    ax.scatter([best], [min(cv_mae)], zorder=3)
    ax.set(xlabel="Elevation coefficient c (m of climb per extra km)",
           ylabel="Grouped cross-validation MAE (h)",
           title="Analysis 2 | Calibrating the elevation coefficient")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, figures, "02_coefficient_calibration")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/utmb_sheet.csv"))
    parser.add_argument("--time-unit", choices=["hours", "minutes", "seconds"], required=True)
    parser.add_argument("--distance-unit", choices=["km", "metres"], default="km")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not args.csv.exists():
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(SOURCE, args.csv)
    digest = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    frame, audit = load_data(args.csv, args.time_unit, args.distance_unit)
    audit.update(time_unit=args.time_unit, distance_unit=args.distance_unit)
    run(frame, audit, args.output, digest)


if __name__ == "__main__":
    main()
