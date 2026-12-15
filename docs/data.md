# Data coverage and provenance

The application uses the repository's bundled CSV snapshots and works offline after dependency installation. Reproduce the inventory with `python -m src.audit_data`. The audit records SHA-256 hashes, missing values, duplicate rows, date coverage and duplicate fixture keys in `reports/data_audit.json`.

| File | Rows | Use and availability |
| --- | --- | --- |
| `matches.csv` | 49,287 | Recorded international scores and fixture metadata from 1872. Training uses 32,101 scored matches from 1990 through 2026-03-31. The 72 unscored rows are excluded. |
| `fifa_ranking_historical.csv` | 67,894 | Ranking points dated 1992-12-31 through 2024-09-19. Eleven rows with missing points are excluded. Ranks are derived within each publication date. |
| `fifa_ranking.csv` | 57,793 | Confederation metadata through 2018-06-07. It contains 37 exact duplicate rows. Metadata lookup selects one record per country. |
| `archive/shootouts.csv` | 675 | Winners of historical shootouts through 2026-03-31. Only known winners and records before the specified cutoff contribute. |
| `archive/goalscorers.csv` | 47,601 | Archived scorer events with 82 exact duplicates, 48 missing scorers and 256 missing minutes. Excluded from training. |
| `archive/former_names.csv` | 36 | Archived aliases and validity dates. Current FIFA joins use the explicit `TEAM_ALIASES` mapping in `feature_engineering.py`. |

The existing snapshots arrived without source URLs, upstream versions, retrieval timestamps or dataset license files. Their original licenses and exact provenance remain unverified. Repository history identifies when files were added but cannot establish the original data publisher. The official ranking website can be used to verify future releases. [FIFA men's rankings](https://inside.fifa.com/fifa-world-ranking/men)

Historical rankings join by normalized team name and the most recent publication strictly before the match date. Same-day publications are excluded because publication and kickoff times are unavailable. Missing team histories use 1,200 points and rank 100. The latest rankings are over two years older than the environment's December 2026 date, so the dashboard displays the ranking cutoff prominently. Historical publication dates establish the evaluation's information boundary, while the availability date of this particular assembled snapshot is unknown.

Match and shootout records use `(date, home_team, away_team)` as fixture identifiers. The match file has one duplicate fixture key for Tahiti–New Caledonia on 1974-02-17, with opposing 2–1 and 1–2 scores. These records predate the training window and appear in historical head-to-head counts. Both records are retained because date-only identifiers cannot distinguish legitimate multiple meetings from data errors. Complete duplicate rows are counted separately. Same-day matches all receive features from the state before that day's results. Scorer event duplicates require event-level adjudication before that table can support future features.

Scores have no separate regulation or extra-time fields. Labels therefore describe the recorded score before any shootout. The application displays that definition and provides an illustrative advancement estimate using smoothed shootout rates. A defensible 90-minute model requires a separately sourced regulation-score field and matching coverage across validation periods. Goal rates are heuristic independent Poisson illustrations. Their accuracy against held-out goal counts remains unmeasured.

# Additional source assessment

StatsBomb Open Data was inspected for competition coverage. Its catalog lists 13 men's international competition-season entries, including selected World Cups, two European Championships, Copa America 2024, AFCON 2023 and a youth World Cup. This coverage does not establish consistent pre-match event histories across the 32,101 senior international matches used here. Adding event or lineup features requires fixture-level matching, youth/senior filtering, historical release dates, availability indicators and a controlled chronological comparison. The published terms request StatsBomb attribution and its logo when sharing derived research. The application currently uses the bundled match and ranking features. [StatsBomb Open Data](https://github.com/statsbomb/open-data) · [Competition catalog](https://github.com/statsbomb/open-data/blob/master/data/competitions.json)

The ranking ablation was evaluated on the same fixtures as the full ensemble. Removing FIFA inputs increased rolling validation log loss from 0.8717 to 0.8743, supporting retention of those inputs. Event datasets were assessed for coverage without adding unvalidated predictors. Future updates should record the source URL, license, snapshot hash, retrieval time, event/publication time and join keys, then run the same evaluation protocol before replacing the production candidate.
