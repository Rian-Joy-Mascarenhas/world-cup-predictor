import hashlib
import importlib.metadata
import tempfile
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
from filelock import FileLock

from .data_preprocessing import SHOOTOUTS_DATA, build_features, load_fifa, load_matches
from .evaluate import evaluate
from .feature_engineering import ShootoutTracker
from .modeling import build_ensemble, fit_candidate

__all__ = ["MODEL_PATH", "build_ensemble", "fingerprint", "train"]

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"


def fingerprint():
    digest = hashlib.sha256()
    paths = [
        ROOT / "requirements.txt",
        *[
            ROOT / "src" / name
            for name in (
                "train_model.py",
                "evaluate.py",
                "modeling.py",
                "predict.py",
                "feature_engineering.py",
                "data_preprocessing.py",
            )
        ],
        ROOT / "data/matches.csv",
        ROOT / "data/fifa_ranking_historical.csv",
        ROOT / "data/fifa_ranking.csv",
        SHOOTOUTS_DATA,
    ]
    for path in paths:
        digest.update(path.read_bytes())
    for name in ("numpy", "pandas", "scikit-learn", "scipy", "joblib"):
        digest.update(importlib.metadata.version(name).encode())
    return digest.hexdigest()


def train(use_cache=False):
    MODEL_PATH.parent.mkdir(exist_ok=True)
    # Serialize refreshes and publish a complete artifact atomically.
    with FileLock(str(MODEL_PATH.parent / ".training.lock")):
        if use_cache and MODEL_PATH.exists():
            try:
                artifact = joblib.load(MODEL_PATH)
                if artifact.get("fingerprint") == fingerprint():
                    return artifact
            except (EOFError, ValueError, KeyError, AttributeError):
                pass
        return _train()


def _train():
    report = evaluate()
    matches = load_matches()
    fifa = load_fifa()
    latest_date = matches.date.max()
    shootouts = ShootoutTracker(SHOOTOUTS_DATA, before=latest_date + timedelta(days=1))
    features, labels, dates, ratings = build_features(matches, fifa)
    full_model = fit_candidate(
        report["selected_model"], np.asarray(features), np.asarray(labels), dates
    )
    score = report["benchmark_2022_2025"][report["selected_model"]]

    teams = sorted(set(matches.home_team) | set(matches.away_team))

    # Precompute team intelligence stats for instant UI lookup
    team_stats = {}
    for team in teams:
        pts, rnk = fifa.get_fifa(team, latest_date)
        conf = fifa.get_confederation(team)
        sh_stats = shootouts.stats(team)
        elo_val = float(ratings.elo[team])
        ppg, gf, ga, cs = ratings._team_form(team)

        team_stats[team] = {
            "elo": round(elo_val, 1),
            "fifa_rank": int(rnk),
            "fifa_points": round(pts, 1),
            "confederation": conf,
            "form_ppg": round(float(ppg), 2),
            "form_gf": round(float(gf), 2),
            "form_ga": round(float(ga), 2),
            "clean_sheet_pct": round(float(cs * 100), 1),
            "shootout_wins": sh_stats["wins"],
            "shootout_total": sh_stats["total"],
            "shootout_win_rate": round(sh_stats["win_rate"] * 100, 1),
        }

    artifact = {
        "model": full_model,
        "fingerprint": fingerprint(),
        "model_name": report["selected_model"],
        "evaluation": report,
        "ranking_date": str(max(values[0].max() for values in fifa.team_data.values()))[
            :10
        ],
        "ratings": ratings,
        "fifa": fifa,
        "shootouts": shootouts,
        "metrics": {
            "accuracy": score["accuracy"],
            "log_loss": score["log_loss"],
            "matches": score["matches"],
            "brier": score["brier"],
        },
        "teams": teams,
        "team_stats": team_stats,
        "global_avg_goals": 1.35,
        "last_result": str(latest_date.date()),
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=MODEL_PATH.parent, suffix=".joblib", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
    try:
        joblib.dump(artifact, temporary_path)
        temporary_path.replace(MODEL_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Artifact successfully cached to {MODEL_PATH}")
    return artifact


if __name__ == "__main__":
    train()
