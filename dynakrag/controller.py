"""Learned state-conditioned controller: AdvantageScorer (Eqs. 1-3) and ContinuationGate (Eq. 4)."""

from __future__ import annotations

import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from dynakrag.features import CONTINUATION_FEATURE_NAMES, action_feature_names
from dynakrag.state import LOOP_ACTIONS


def compute_action_advantage(
    *,
    action: str,
    current_support: float,
    next_support: float,
    delayed_gap_gain: float = 0.0,
    sufficiency_positive: bool = False,
    lambda_opportunity: float = 0.0,
    beta_cost: float = 0.0,
    exec_cost: float = 0.0,
) -> float:
    """Compute the stop-normalized counterfactual action advantage A_{lambda,beta}(s, a).

    Implements Equations (1)--(3) in the paper:
    - Stopping reference: A(s, stop_answer) = 0.
    - Sufficiency check (Eq. 2):
        * positive judgment -> 0 - lambda * U(s) - beta * c_exec
        * negative judgment -> rho(s)(1 - U(s)) - lambda * U(s) - beta * c_exec,
          where ``delayed_gap_gain`` estimates rho(s)(1 - U(s)) via the two-step
          counterfactual support gain of the enabled ``gap_query``.
    - Acquisition actions (Eqs. 1 & 3):
        A(s, a) = U(T^+(s, a)) - (1 + lambda) * U(s) - beta * c_exec(a).
    """
    if action == "stop_answer":
        return 0.0
    if action == "sufficiency_check":
        gap_term = 0.0 if sufficiency_positive else float(delayed_gap_gain)
        return gap_term - lambda_opportunity * current_support - beta_cost * exec_cost
    return (
        float(next_support)
        - (1.0 + lambda_opportunity) * float(current_support)
        - beta_cost * float(exec_cost)
    )


def _positive_class_scores(model: Any, values: np.ndarray) -> np.ndarray:
    if not hasattr(model, "predict_proba"):
        return np.clip(model.predict(values), 0.0, 1.0)
    probs = np.asarray(model.predict_proba(values), dtype=np.float64)
    classes = list(getattr(model, "classes_", []))
    if 1 not in classes:
        return np.zeros(values.shape[0], dtype=np.float64)
    return probs[:, classes.index(1)]


def _question_level_split(
    rows: Sequence[dict[str, Any]],
    *,
    calibration_fraction: float = 0.2,
    seed: int = 13,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows at the question-ID level so prefixes of the same question never cross splits."""
    ids = sorted({str(row["id"]) for row in rows})
    rng = np.random.default_rng(seed)
    shuffled = [ids[i] for i in rng.permutation(len(ids))]
    if len(shuffled) <= 1 or calibration_fraction <= 0.0:
        return list(rows), list(rows)
    cut = int(len(shuffled) * (1.0 - max(0.0, min(calibration_fraction, 0.9))))
    cut = min(max(cut, 1), len(shuffled) - 1)
    fit_ids = set(shuffled[:cut])
    cal_ids = set(shuffled[cut:])
    fit_rows = [row for row in rows if str(row["id"]) in fit_ids]
    cal_rows = [row for row in rows if str(row["id"]) in cal_ids] or fit_rows
    return fit_rows, cal_rows


def _set_deterministic_inference(estimator: Any) -> Any:
    if estimator is not None and hasattr(estimator, "n_jobs"):
        estimator.n_jobs = 1
    return estimator


@dataclass
class AdvantageScorer:
    """Random-forest regressor predicting stop-normalized action advantage A_hat(s, a)."""

    regressor: RandomForestRegressor
    feature_names: list[str]
    action_set: list[str]
    summary: dict[str, Any]

    def score(self, features: Sequence[float]) -> float:
        x = np.asarray([features], dtype=np.float32)
        return float(self.regressor.predict(x)[0])

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, path: str | Path) -> "AdvantageScorer":
        with Path(path).open("rb") as handle:
            obj = pickle.load(handle)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected AdvantageScorer checkpoint, got {type(obj).__name__}")
        _set_deterministic_inference(obj.regressor)
        return obj

    @classmethod
    def fit(
        cls,
        rows: Sequence[dict[str, Any]],
        *,
        action_set: Sequence[str] = LOOP_ACTIONS,
        n_estimators: int = 300,
        min_samples_leaf: int = 8,
        calibration_fraction: float = 0.2,
        seed: int = 13,
    ) -> "AdvantageScorer":
        labeled = [r for r in rows if r.get("features") is not None and r.get("advantage") is not None]
        if not labeled:
            raise ValueError("AdvantageScorer.fit requires labeled rows with 'features' and 'advantage'.")

        actions = list(labeled[0].get("action_set") or action_set)
        feat_names = list(labeled[0].get("feature_names") or action_feature_names(actions))
        fit_rows, cal_rows = _question_level_split(
            labeled, calibration_fraction=calibration_fraction, seed=seed
        )

        x_fit = np.asarray([r["features"] for r in fit_rows], dtype=np.float32)
        y_fit = np.asarray([float(r["advantage"]) for r in fit_rows], dtype=np.float32)
        x_cal = np.asarray([r["features"] for r in cal_rows], dtype=np.float32)
        y_cal = np.asarray([float(r["advantage"]) for r in cal_rows], dtype=np.float32)

        action_counts = Counter(str(r.get("action") or "") for r in fit_rows)
        weights = np.asarray(
            [1.0 / max(action_counts[str(r.get("action") or "")], 1) for r in fit_rows],
            dtype=np.float32,
        )
        weights *= len(weights) / max(float(np.sum(weights)), 1e-9)

        reg = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=seed,
            n_jobs=-1,
        )
        reg.fit(x_fit, y_fit, sample_weight=weights)
        _set_deterministic_inference(reg)

        fit_pred = reg.predict(x_fit)
        cal_pred = reg.predict(x_cal)
        summary = {
            "n_fit_rows": len(fit_rows),
            "n_cal_rows": len(cal_rows),
            "n_estimators": n_estimators,
            "min_samples_leaf": min_samples_leaf,
            "seed": seed,
            "fit_mae": float(mean_absolute_error(y_fit, fit_pred)),
            "cal_mae": float(mean_absolute_error(y_cal, cal_pred)),
            "cal_mse": float(mean_squared_error(y_cal, cal_pred)),
            "cal_r2": float(r2_score(y_cal, cal_pred)) if len(set(y_cal.tolist())) > 1 else 0.0,
        }
        return cls(regressor=reg, feature_names=feat_names, action_set=actions, summary=summary)


@dataclass
class ContinuationDecision:
    """Output of the learned continuation gate g(s_t) (Equation 4)."""

    should_continue: bool
    p_continue: float
    p_bad_stop: float
    predicted_gain: float
    workload_score: float


def calibrate_continuation_thresholds(
    rows: Sequence[dict[str, Any]],
    *,
    p_continue: np.ndarray,
    p_bad_stop: np.ndarray,
    predicted_gain: np.ndarray,
) -> dict[str, float]:
    """Grid-calibrate (tau_p, tau_b, tau_C) on the held-out 20% question split."""
    if not rows:
        return {"tau_p": 0.5, "tau_b": 0.2, "tau_C": -1.0, "objective": 0.0}

    labels = [int(float(r.get("continuation_label", 0.0)) > 0.0) for r in rows]
    bad_labels = [int(float(r.get("bad_stop", 0.0)) > 0.0) for r in rows]

    best: dict[str, float] | None = None
    best_key: tuple[float, float, float, float] | None = None

    for tau_p in (0.30, 0.40, 0.50, 0.60, 0.70):
        for tau_b in (0.10, 0.20, 0.30, 0.40, 0.50):
            for tau_c in (-1.0, -0.05, -0.01, 0.0, 0.02):
                tp = fp = fn = bad_tp = bad_fn = selected = 0
                for i, y in enumerate(labels):
                    pc = float(p_continue[i])
                    pb = float(p_bad_stop[i])
                    gain = float(predicted_gain[i])
                    c_score = pc * max(gain, pb)
                    pred = (pc >= tau_p or pb >= tau_b) and (c_score >= tau_c)
                    if pred:
                        selected += 1
                    if pred and y:
                        tp += 1
                    elif pred and not y:
                        fp += 1
                    elif y:
                        fn += 1
                    if bad_labels[i]:
                        if pred:
                            bad_tp += 1
                        else:
                            bad_fn += 1

                precision = tp / max(tp + fp, 1)
                recall = tp / max(tp + fn, 1)
                f1 = 2.0 * precision * recall / max(precision + recall, 1e-9)
                bad_recall = bad_tp / max(bad_tp + bad_fn, 1)
                sel_rate = selected / max(len(rows), 1)
                objective = f1 + 0.05 * bad_recall - 0.01 * sel_rate
                key = (objective, f1, bad_recall, -sel_rate)
                if best_key is None or key > best_key:
                    best_key = key
                    best = {
                        "tau_p": float(tau_p),
                        "tau_b": float(tau_b),
                        "tau_C": float(tau_c),
                        "f1": float(f1),
                        "bad_stop_recall": float(bad_recall),
                        "selected_rate": float(sel_rate),
                        "objective": float(objective),
                    }
    assert best is not None
    return best


@dataclass
class ContinuationGate:
    """Three-forest continuation gate implementing Equation (4):

        g(s_t) = I[(p_cont >= tau_p or p_bad >= tau_b) and C(s_t) >= tau_C],

    where C(s_t) = p_cont * max(predicted_gain, p_bad).
    """

    continue_classifier: RandomForestClassifier
    answer_gain_regressor: RandomForestRegressor
    bad_stop_classifier: RandomForestClassifier
    feature_names: list[str]
    thresholds: dict[str, float]
    summary: dict[str, Any]

    def decide(self, features: Sequence[float]) -> ContinuationDecision:
        x = np.asarray([features], dtype=np.float32)
        p_cont = float(_positive_class_scores(self.continue_classifier, x)[0])
        p_bad = float(_positive_class_scores(self.bad_stop_classifier, x)[0])
        gain = max(0.0, float(self.answer_gain_regressor.predict(x)[0]))
        c_score = p_cont * max(gain, p_bad)

        tau_p = float(self.thresholds["tau_p"])
        tau_b = float(self.thresholds["tau_b"])
        tau_c = float(self.thresholds["tau_C"])
        should_continue = (p_cont >= tau_p or p_bad >= tau_b) and (c_score >= tau_c)
        return ContinuationDecision(
            should_continue=should_continue,
            p_continue=p_cont,
            p_bad_stop=p_bad,
            predicted_gain=gain,
            workload_score=c_score,
        )

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, path: str | Path) -> "ContinuationGate":
        with Path(path).open("rb") as handle:
            obj = pickle.load(handle)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected ContinuationGate checkpoint, got {type(obj).__name__}")
        _set_deterministic_inference(obj.continue_classifier)
        _set_deterministic_inference(obj.answer_gain_regressor)
        _set_deterministic_inference(obj.bad_stop_classifier)
        return obj

    @classmethod
    def fit(
        cls,
        rows: Sequence[dict[str, Any]],
        *,
        n_estimators: int = 300,
        min_samples_leaf: int = 8,
        calibration_fraction: float = 0.2,
        seed: int = 13,
    ) -> "ContinuationGate":
        labeled = [
            r for r in rows if r.get("features") is not None and r.get("continuation_label") is not None
        ]
        if not labeled:
            raise ValueError("ContinuationGate.fit requires labeled rows.")

        feat_names = list(labeled[0].get("feature_names") or CONTINUATION_FEATURE_NAMES)
        fit_rows, cal_rows = _question_level_split(
            labeled, calibration_fraction=calibration_fraction, seed=seed
        )

        x_fit = np.asarray([r["features"] for r in fit_rows], dtype=np.float32)
        x_cal = np.asarray([r["features"] for r in cal_rows], dtype=np.float32)
        y_cont = np.asarray([int(float(r["continuation_label"]) > 0.0) for r in fit_rows], dtype=np.int64)
        y_gain = np.asarray([float(r.get("answer_gain", 0.0)) for r in fit_rows], dtype=np.float32)
        y_bad = np.asarray([int(float(r.get("bad_stop", 0.0)) > 0.0) for r in fit_rows], dtype=np.int64)

        class_counts = Counter(int(v) for v in y_cont)
        action_counts = Counter(str(r.get("action") or "") for r in fit_rows)
        weights = np.asarray(
            [
                1.0
                / max(class_counts[int(lbl)], 1)
                / (max(action_counts[str(r.get("action") or "")], 1) ** 0.5)
                for lbl, r in zip(y_cont, fit_rows)
            ],
            dtype=np.float32,
        )
        weights *= len(weights) / max(float(np.sum(weights)), 1e-9)

        cont_clf = RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=seed,
            n_jobs=-1,
        )
        cont_clf.fit(x_fit, y_cont, sample_weight=weights)

        gain_reg = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=seed + 1,
            n_jobs=-1,
        )
        gain_reg.fit(x_fit, y_gain, sample_weight=weights)

        bad_clf = RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=seed + 2,
            n_jobs=-1,
        )
        bad_clf.fit(x_fit, y_bad, sample_weight=weights)

        _set_deterministic_inference(cont_clf)
        _set_deterministic_inference(gain_reg)
        _set_deterministic_inference(bad_clf)

        cal_cont = _positive_class_scores(cont_clf, x_cal)
        cal_bad = _positive_class_scores(bad_clf, x_cal)
        cal_gain = np.clip(gain_reg.predict(x_cal), 0.0, 1.0)
        thresholds = calibrate_continuation_thresholds(
            cal_rows,
            p_continue=cal_cont,
            p_bad_stop=cal_bad,
            predicted_gain=cal_gain,
        )
        summary = {
            "n_fit_rows": len(fit_rows),
            "n_cal_rows": len(cal_rows),
            "n_estimators": n_estimators,
            "min_samples_leaf": min_samples_leaf,
            "seed": seed,
            "thresholds": thresholds,
        }
        return cls(
            continue_classifier=cont_clf,
            answer_gain_regressor=gain_reg,
            bad_stop_classifier=bad_clf,
            feature_names=feat_names,
            thresholds=thresholds,
            summary=summary,
        )
