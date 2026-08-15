"""
A stacking classifier whose meta-features respect time order.

Why this exists rather than `sklearn.ensemble.StackingClassifier`:

    StackingClassifier(estimators=..., cv=TimeSeriesSplit(5)).fit(X, y)
    ValueError: cross_val_predict only works for partitions

sklearn builds its meta-features with `cross_val_predict`, which requires the CV
splitter to be a **partition** -- every sample must appear in exactly one test
fold. `TimeSeriesSplit` is deliberately not a partition: the earliest block is
only ever training data and is never predicted out-of-fold. So the built-in
stack cannot be given a time-series CV at all, and using `KFold` instead would
train on 2024 to predict 2020 -- leakage, and a scenario that cannot occur in
deployment.

This implementation does the same job under the correct constraint:

  1. Walk the `TimeSeriesSplit` folds. For each fold, fit every base learner on
     the past block and predict the future block. Those predictions are the
     out-of-fold meta-features, and each one is generated **only from data that
     precedes it**.
  2. Fit the meta-learner on the rows that received meta-features -- the
     earliest block is dropped, which is the honest cost of respecting time.
  3. Refit the base learners on the full training set for inference.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone


class TimeSeriesStackingClassifier(ClassifierMixin, BaseEstimator):
    """Stacking with strictly past-only out-of-fold meta-features.

    Parameters
    ----------
    estimators : list of (name, estimator)
        Base learners. Diversity of inductive bias matters more than count.
    final_estimator : estimator
        The meta-learner, fitted on base-learner probabilities.
    cv : splitter
        Any splitter; intended for TimeSeriesSplit. Need not be a partition.
    passthrough : bool
        If True the meta-learner also sees the raw features.
    """

    def __init__(self, estimators, final_estimator, cv, passthrough=False):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.cv = cv
        self.passthrough = passthrough

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _rows(X, idx):
        return X.iloc[idx] if hasattr(X, "iloc") else X[idx]

    def _meta_matrix(self, X, fitted):
        cols = [est.predict_proba(X)[:, 1] for est in fitted]
        meta = np.column_stack(cols)
        if self.passthrough:
            raw = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
            meta = np.hstack([meta, raw])
        return meta

    # -- sklearn API -----------------------------------------------------
    def fit(self, X, y):
        y = np.asarray(y)
        n_samples, n_base = len(y), len(self.estimators)

        # 1. out-of-fold meta-features, each from past folds only
        oof = np.full((n_samples, n_base), np.nan)
        for train_idx, test_idx in self.cv.split(X):
            for j, (_, estimator) in enumerate(self.estimators):
                fold_model = clone(estimator).fit(
                    self._rows(X, train_idx), y[train_idx])
                oof[test_idx, j] = fold_model.predict_proba(
                    self._rows(X, test_idx))[:, 1]

        covered = ~np.isnan(oof).any(axis=1)
        if not covered.any():
            raise ValueError("no sample received out-of-fold predictions")
        self.n_meta_rows_ = int(covered.sum())
        self.n_dropped_rows_ = int((~covered).sum())

        meta = oof[covered]
        if self.passthrough:
            raw = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
            meta = np.hstack([meta, raw[covered]])

        # 2. meta-learner, on past-only predictions
        self.final_estimator_ = clone(self.final_estimator).fit(meta, y[covered])

        # 3. base learners refitted on everything, for inference
        self.estimators_ = [clone(est).fit(X, y) for _, est in self.estimators]
        self.named_estimators_ = dict(
            zip([n for n, _ in self.estimators], self.estimators_))
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return self.final_estimator_.predict_proba(
            self._meta_matrix(X, self.estimators_))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
