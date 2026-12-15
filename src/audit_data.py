"""Describe the exact local inputs without downloading or rewriting source data."""

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def audit():
    result = {}
    for path in sorted((ROOT / "data").rglob("*.csv")):
        frame = pd.read_csv(path)
        info = {
            "rows": len(frame),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "exact_duplicate_rows": int(frame.duplicated().sum()),
            "missing_by_column": {
                column: int(count)
                for column, count in frame.isna().sum().items()
                if count
            },
        }
        date_column = "date" if "date" in frame else "rank_date"
        if date_column in frame:
            info["first_date"] = frame[date_column].min()
            info["last_date"] = frame[date_column].max()
        keys = ["date", "home_team", "away_team"]
        if all(key in frame for key in keys) and path.name != "goalscorers.csv":
            info["duplicate_fixture_keys"] = int(frame.duplicated(keys).sum())
        result[str(path.relative_to(ROOT))] = info
    target = ROOT / "reports/data_audit.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    for name, item in audit().items():
        print(
            f"{name}: {item['rows']} rows, {item['exact_duplicate_rows']} exact duplicates"
        )
