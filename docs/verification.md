# Verification evidence

The Python regression suite exercises nine cases covering historical ranking cutoffs, same-date isolation, calibration chronology, shootout history cutoffs, probability endpoints, the Austria–Burundi regression, goal-market tails, invalid teams and dashboard interactions. Run it from the repository root with `python -m unittest discover -s tests -v`.

The Playwright workflow submits Austria–Burundi through the visible controls, opens scoreline details and model performance, visits head-to-head and team comparison, and runs a featured World Cup simulation. It verifies visible keyboard focus and page width at 360, 768 and 1440 pixels. The captured views are available in [desktop](desktop.png), [tablet](tablet.png) and [mobile](mobile.png).

Axe-core scans for WCAG 2.0, 2.1 and 2.2 A/AA rules passed for the three initial layouts, expanded forecast details and all other tabs. The report records Chromium version, viewport sizes, focus outline and findings. Automated checks cover the scanned states and supplement manual visual inspection. [Browser report](../reports/accessibility.json)

# Contrast measurements

The following values use WCAG relative luminance and the rendered palette. Caption opacity is explicitly reset to one. Browser scanning verified the actual page after this correction. Input boundaries and focus outlines use a minimum ratio of 3 to 1. Normal text uses a minimum of 4.5 to 1.

| Element | Foreground | Background | Ratio | Minimum |
| --- | --- | --- | --- | --- |
| Body on canvas | `#17263b` | `#f7f5ef` | 13.99 to 1 | 4.5 to 1 |
| Secondary text on canvas | `#526174` | `#f7f5ef` | 5.80 to 1 | 4.5 to 1 |
| Secondary text on white | `#526174` | `#ffffff` | 6.32 to 1 | 4.5 to 1 |
| Forecast title | `#ffffff` | `#17263b` | 15.25 to 1 | 4.5 to 1 |
| Forecast secondary text | `#c5cfdb` | `#17263b` | 9.68 to 1 | 4.5 to 1 |
| Primary action | `#ffffff` | `#a63d12` | 6.37 to 1 | 4.5 to 1 |
| Primary hover | `#ffffff` | `#84300e` | 8.71 to 1 | 4.5 to 1 |
| Home outcome | `#203f70` | `#ffffff` | 10.47 to 1 | 4.5 to 1 |
| Draw outcome | `#596579` | `#ffffff` | 5.90 to 1 | 4.5 to 1 |
| Away outcome | `#006958` | `#ffffff` | 6.64 to 1 | 4.5 to 1 |
| Input border on white | `#788496` | `#ffffff` | 3.79 to 1 | 3 to 1 |
| Input border on canvas | `#788496` | `#f7f5ef` | 3.48 to 1 | 3 to 1 |
| Focus outline on canvas | `#a63d12` | `#f7f5ef` | 5.84 to 1 | 3 to 1 |

The same outcome colors identify home wins, draws and away wins throughout the forecast. Labels and numeric probabilities carry the meaning independently of color. Tabs, controls and the primary action have visible focus and selected states. Default, hover and focus colors are included in the measured palette.

# Model limitations

The selected ensemble improves the existing 4,249-match benchmark from 0.8768 to 0.8756 log loss. The absolute accuracy change is approximately 0.07 percentage points. The 165-match later sample scores 54.55% accuracy. These results support transparent comparisons of the implemented candidates. Larger independent samples are needed for a broad improvement claim.

Historical FIFA data ends in September 2024. Score records lack explicit regulation and extra-time separation. Advancement probabilities and heuristic goal estimates still need independent validation. Source licenses for the pre-existing CSV snapshots remain unverified. Dataset provenance and the choice to retain existing predictors are recorded in [data documentation](data.md).
