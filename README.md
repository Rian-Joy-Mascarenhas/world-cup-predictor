# Matchday — International football forecasts

A Streamlit dashboard for exploring international football match outcomes, head-to-head records, team form and hypothetical World Cup fixtures. The interface uses an ivory canvas, navy forecast panel, labelled probability cards, keyboard focus indicators and a layout that stacks on mobile.

**Live app:** [Open Matchday on Streamlit](https://rian-joy-mascarenhas-world-cup-predicto-appstreamlit-app-crma0r.streamlit.app/)

![Matchday desktop dashboard](docs/desktop.png)

## Run locally

Use Python 3.12 or 3.13. From the repository root, create a virtual environment and install the recorded dependency versions.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.lock
streamlit run app/streamlit_app.py
```

On Windows, activate with `venv\Scripts\Activate.ps1`. The first launch evaluates the model candidates, trains the selected model, and caches `models/model.joblib`. Subsequent launches reuse the artifact. Changes to model code, source datasets or relevant dependency versions trigger a refresh. Concurrent refreshes are serialized and model artifacts are published atomically.

`requirements.txt` contains supported version ranges. `requirements.lock` records the Python 3.12 environment used for the reported results. Alternative dependency versions should be evaluated before updating the recorded benchmark.

## Forecast interpretation

Home win, draw and away win probabilities describe the recorded historical score before any shootout. Historical scores may include extra time. The separate advancement estimate combines the match probabilities with Elo and smoothed shootout history. It is illustrative and has not been independently validated.

The expandable scoreline view uses independent Poisson goal rates estimated from Elo and recent form. Those rates are heuristic. The over-2.5 and both-teams-to-score calculations include the full distribution tails.

The model uses chronological Elo, ten-match rolling form, tournament importance, prior head-to-head results and historical FIFA points/ranks. Rankings published on the match date are excluded. Every fixture on a date uses the state before that day's results.

## Evaluation

Candidate selection uses weighted log loss across three rolling validation periods covering 2016–2021. Candidates include class frequencies, an Elo-based multinomial model, the full linear model, a linear/tree ensemble, a FIFA-feature ablation and an ensemble with chronological temperature calibration.

The full ensemble has the best rolling validation log loss, 0.8717, and ships as the selected model. The previously inspected 2022–2025 period remains an existing benchmark.

| Model | Benchmark accuracy | Log loss | Brier score |
| --- | --- | --- | --- |
| Original ensemble | 60.08% | 0.8768 | 0.5156 |
| Selected ensemble with strict ranking cutoff | 60.16% | 0.8756 | 0.5148 |
| Elo baseline | 60.04% | 0.8781 | 0.5161 |
| Class frequencies | 47.63% | 1.0514 | 0.6342 |

All benchmark rows cover the same 4,249 matches. The later check covers 165 scored fixtures through 2026-03-31, with 54.55% accuracy and 0.9136 log loss. That sample was inspected after selection and is now an observed benchmark. General accuracy gains require stronger evidence and a larger later sample.

Reproduce model evaluation, training and data inspection from the repository root.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m src.evaluate
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m src.train_model
python -m src.audit_data
python -m unittest discover -s tests -v
```

The thread limits are optional shell settings for machines with limited CPU resources. `reports/evaluation.json` includes fold results, all candidate metrics, class-wise calibration bins and competition slices. Its Brier score sums squared errors over the three outcomes and averages over matches. Production refits the selected candidate using all scored data.

## Data and interface verification

The bundled matches end at 2026-03-31 for scored fixtures. Historical rankings end at 2024-09-19. Dataset provenance, missing values, duplicate records, alias handling and the StatsBomb coverage assessment are documented in [docs/data.md](docs/data.md). Current squad and injury information are outside the model's coverage.

Nine regression tests cover same-day feature isolation, ranking cutoffs, chronological calibration, shootout smoothing, probability normalization, goal-market tails and dashboard interactions. Browser checks exercise prediction submission, the other tabs and keyboard focus. They scan WCAG A/AA rules using axe-core and capture desktop, tablet and 360-pixel mobile screenshots. See [verification results](docs/verification.md) and the [mobile capture](docs/mobile.png).

Run browser checks with Streamlit already running and Playwright, Chromium and `@axe-core/playwright` available in your development tools environment.

```bash
node tests/browser.cjs
```

`APP_URL` overrides the default local app address. `CHROMIUM_PATH` optionally selects an installed Chromium executable. `NODE_PATH` can point to an external development tools directory. The script writes screenshots to `docs/` and results to `reports/accessibility.json`.
