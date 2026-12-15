"""Run with python -m src.evaluate. Reports contain only out-of-time predictions."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, log_loss

from .data_preprocessing import build_features, load_fifa, load_matches
from .modeling import CANDIDATES, fit_candidate

REPORT_PATH = Path(__file__).resolve().parents[1] / "reports" / "evaluation.json"
OUTCOMES = ("Home win", "Draw", "Away win")


def metrics(labels, probabilities):
    calibration = {}
    for outcome, name in enumerate(OUTCOMES):
        bins = []
        bin_indices = np.minimum((probabilities[:, outcome] * 10).astype(int), 9)
        for index in range(10):
            mask = bin_indices == index
            if mask.any():
                bins.append(
                    {
                        "count": int(mask.sum()),
                        "predicted": float(probabilities[mask, outcome].mean()),
                        "observed": float((labels[mask] == outcome).mean()),
                    }
                )
        calibration[name] = {
            "bins": bins,
            "ece": sum(
                item["count"] * abs(item["predicted"] - item["observed"])
                for item in bins
            )
            / len(labels),
        }
    return {
        "matches": len(labels),
        "accuracy": float(accuracy_score(labels, probabilities.argmax(axis=1))),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1, 2])),
        "brier": float(np.square(probabilities - np.eye(3)[labels]).sum(axis=1).mean()),
        "calibration": calibration,
    }


def evaluate():
    matches = load_matches()
    fifa = load_fifa()
    features, labels, dates, _ = build_features(matches, fifa)
    features, labels = np.asarray(features), np.asarray(labels)
    folds = []
    for start, end in [
        ("2016-01-01", "2018-01-01"),
        ("2018-01-01", "2020-01-01"),
        ("2020-01-01", "2022-01-01"),
    ]:
        train_mask, test_mask = dates < start, (dates >= start) & (dates < end)
        results = {}
        for name in CANDIDATES:
            model = fit_candidate(
                name, features[train_mask], labels[train_mask], dates[train_mask]
            )
            results[name] = metrics(
                labels[test_mask], model.predict_proba(features[test_mask])
            )
        folds.append({"start": start, "end_exclusive": end, "results": results})
        print(f"Rolling validation {start} to {end} complete.", flush=True)
    losses = {
        name: sum(
            fold["results"][name]["log_loss"] * fold["results"][name]["matches"]
            for fold in folds
        )
        / sum(fold["results"][name]["matches"] for fold in folds)
        for name in CANDIDATES
    }
    selected = min(losses, key=losses.get)
    print(f"Selected {selected} using rolling log loss only.", flush=True)

    train_mask = dates < "2022-01-01"
    test_mask = (dates >= "2022-01-01") & (dates < "2026-01-01")
    benchmark = {}
    selected_probabilities = None
    for name in CANDIDATES:
        model = fit_candidate(
            name, features[train_mask], labels[train_mask], dates[train_mask]
        )
        probabilities = model.predict_proba(features[test_mask])
        benchmark[name] = metrics(labels[test_mask], probabilities)
        if name == selected:
            selected_probabilities = probabilities

    # Reproduce the old same-day ranking lookup on exactly the same match rows.
    fifa.allow_same_day = True
    legacy_features, _, _, _ = build_features(matches, fifa)
    legacy_features = np.asarray(legacy_features)
    legacy = fit_candidate(
        "ensemble", legacy_features[train_mask], labels[train_mask], dates[train_mask]
    )
    benchmark["legacy_ensemble"] = metrics(
        labels[test_mask], legacy.predict_proba(legacy_features[test_mask])
    )

    tournaments = matches.loc[test_mask, "tournament"].reset_index(drop=True)
    major = tournaments.isin(
        [
            "FIFA World Cup",
            "UEFA Euro",
            "Copa América",
            "African Cup of Nations",
            "AFC Asian Cup",
            "CONCACAF Gold Cup",
        ]
    )
    qualifiers = tournaments.str.contains("qualification", case=False)
    friendlies = tournaments.eq("Friendly")
    slices = {}
    for name, mask in {
        "major_tournaments": major,
        "qualifiers": qualifiers,
        "friendlies": friendlies,
        "other": ~(major | qualifiers | friendlies),
    }.items():
        if mask.any():
            slices[name] = metrics(
                labels[test_mask][mask], selected_probabilities[mask]
            )

    future_mask = dates >= "2026-01-01"
    final_check = None
    if future_mask.any():
        model = fit_candidate(
            selected, features[~future_mask], labels[~future_mask], dates[~future_mask]
        )
        final_check = metrics(
            labels[future_mask], model.predict_proba(features[future_mask])
        )
        final_check["start"] = "2026-01-01"
        final_check["last_result"] = str(dates.max().date())

    report = {
        "selected_model": selected,
        "selection_metric": "weighted rolling multiclass log loss",
        "rolling_losses": losses,
        "rolling_folds": folds,
        "benchmark_2022_2025": benchmark,
        "selected_model_slices": slices,
        "later_check_2026": final_check,
        "label_definition": "Recorded score outcome, potentially including extra time; excludes shootout winner.",
        "brier_definition": "Sum of squared errors across three outcomes, averaged over matches (0 to 2).",
        "protocol": "Rolling pre-match features update after each date. Estimators stay fixed within each evaluation period. Later check is inspected once after selection; future reuse makes it a benchmark.",
        "data_rows": len(matches),
        "last_result": str(dates.max().date()),
    }
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    report = evaluate()
    for name, score in report["benchmark_2022_2025"].items():
        print(
            f"{name:22} accuracy={score['accuracy']:.4f} log_loss={score['log_loss']:.4f} brier={score['brier']:.4f}"
        )
