"""Reproducible candidates and chronological probability calibration."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CANDIDATES = (
    "frequency",
    "elo",
    "linear",
    "ensemble",
    "no_fifa",
    "calibrated_ensemble",
)


def build_ensemble():
    return VotingClassifier(
        estimators=[
            ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
            (
                "hgb",
                HistGradientBoostingClassifier(
                    random_state=42, max_iter=200, min_samples_leaf=30
                ),
            ),
        ],
        voting="soft",
        weights=[1.0, 1.0],
    )


class ForecastModel:
    def __init__(self, estimator, columns, temperature=1.0):
        self.estimator = estimator
        self.columns = columns
        self.temperature = temperature
        self.classes_ = np.array([0, 1, 2])

    def predict_proba(self, features):
        probabilities = self.estimator.predict_proba(
            np.asarray(features)[:, self.columns]
        )
        return softmax(
            np.log(np.clip(probabilities, 1e-12, 1)) / self.temperature, axis=1
        )

    def predict(self, features):
        return self.predict_proba(features).argmax(axis=1)


def fit_candidate(name, features, labels, dates):
    columns = list(range(features.shape[1]))
    estimator = build_ensemble()
    if name == "frequency":
        estimator = DummyClassifier(strategy="prior")
    elif name in ("elo", "linear"):
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        if name == "elo":
            columns = [0, 7]
    elif name == "no_fifa":
        columns = [index for index in columns if index not in (1, 2)]

    model = ForecastModel(estimator, columns)
    if name != "calibrated_ensemble":
        estimator.fit(features[:, columns], labels)
        return model

    # Calibration observations occur strictly after estimator training observations.
    calibration_start = dates.max() - pd.DateOffset(years=2)
    fit_mask = dates < calibration_start
    calibration_mask = ~fit_mask
    estimator.fit(features[fit_mask][:, columns], labels[fit_mask])
    logits = np.log(
        np.clip(
            estimator.predict_proba(features[calibration_mask][:, columns]), 1e-12, 1
        )
    )
    targets = labels[calibration_mask]

    def loss(temperature):
        calibrated = softmax(logits / temperature, axis=1)
        return -np.log(calibrated[np.arange(len(targets)), targets]).mean()

    result = minimize_scalar(loss, bounds=(0.5, 3.0), method="bounded")
    model.temperature = float(result.x)
    return model
