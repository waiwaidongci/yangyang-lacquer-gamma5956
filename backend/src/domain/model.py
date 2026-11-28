"""Forward holdout and Gamma GLM using only the retained training records.

The design matrix is built from per-piece observations and, for batches that
only recorded a combined total, from the remaining-hours observation produced by
:mod:`groups`.  A combined group never contributes more than one observation
and its hours are never split across pieces.
"""

from dataclasses import dataclass
from math import ceil, fsum
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import GammaRegressor
from sklearn.preprocessing import StandardScaler

from .groups import Observation, observations_for
from .records import FEATURES, Row, group_members, is_aggregate


@dataclass(frozen=True)
class Partition:
    train: list[Row]
    holdout: list[Row]
    excluded: list[Row]
    planned: list[Row]


def chronological_split(rows: list[Row], holdout_percent: float) -> Partition:
    ordered = sorted(rows, key=lambda row: (row["work_date"], row["id"]))
    history = [row for row in ordered if row["record_type"] == "history"]
    dates = sorted({row["work_date"] for row in history})
    day_count = max(2, ceil(len(dates) * holdout_percent / 100))
    cutoff = dates[-day_count]

    membership = group_members(history)
    group_of = {row["id"]: group_id for group_id, members in membership.items() for row in members}
    holdout_ids = {row["id"] for row in history if row["work_date"] >= cutoff}
    # A combined-hours group is one experimental unit.  If any of its records
    # falls on the held-out side, the whole group is held out; it is never split
    # between training and holdout.
    for group_id, members in membership.items():
        if any(row["id"] in holdout_ids for row in members):
            holdout_ids.update(row["id"] for row in members)

    holdout = [row for row in history if row["id"] in holdout_ids]
    holdout_batches = {row["prep_batch"] for row in holdout}
    # Earlier rows that share a preparation batch with a held-out row leak the
    # held-out conditions into training, so they are isolated.  A group is
    # isolated as one unit: either every member stays in training or every
    # member is excluded, never a split.
    excluded_group_ids = {
        group_id
        for group_id, members in membership.items()
        if not any(row["id"] in holdout_ids for row in members)
        and any(row["prep_batch"] in holdout_batches for row in members)
    }

    train = []
    excluded = []
    for row in history:
        if row["id"] in holdout_ids:
            continue
        group_id = group_of.get(row["id"])
        if group_id is None:
            leaks = row["prep_batch"] in holdout_batches
        else:
            leaks = group_id in excluded_group_ids
        (excluded if leaks else train).append(row)

    if len(train) < 16 or len({row["work_date"] for row in train}) < 6:
        raise ValueError("配漆批次隔离后，训练集须至少保留 16 条工单和 6 个作业日。请补齐较早历史或减少留出比例。")
    if len(holdout) < 4:
        raise ValueError("留出日期须至少覆盖 4 条已完工工单。请补齐末期历史或提高留出比例。")
    if not any(not is_aggregate(row) for row in holdout):
        raise ValueError("留出集没有逐件实测工单，无法按实测粒度评分。请补充晚期逐件实测记录或调整留出比例。")
    return Partition(train, holdout, excluded, [row for row in ordered if row["record_type"] == "planned"])


def feature_matrix(rows: list[Row]) -> np.ndarray:
    return np.asarray([[row[key] for key in FEATURES] for row in rows], dtype=float)


def observation_matrix(observations: list[Observation]) -> np.ndarray:
    return np.asarray([observation.features for observation in observations], dtype=float)


@dataclass(frozen=True)
class Fit:
    scaler: StandardScaler
    model: GammaRegressor
    train_mean: float
    feature_min: np.ndarray
    feature_max: np.ndarray
    observations: tuple[Observation, ...] = ()

    def predict(self, rows: list[Row]) -> list[float]:
        if not rows:
            return []
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                predictions = self.model.predict(self.scaler.transform(feature_matrix(rows)))
        except FloatingPointError as error:
            raise ValueError("预测超出计算范围，请检查工艺条件的跨度及训练数据。") from error
        if not np.all(np.isfinite(predictions) & (predictions > 0)):
            raise ValueError("模型未能生成有效的正值工时，请检查工艺条件的跨度及训练数据。")
        return predictions.tolist()


def fit_gamma(train: list[Row], alpha: float) -> Fit:
    observations = observations_for(train)
    features = observation_matrix(observations)
    targets = [observation.target for observation in observations]
    # The reference baseline is an average per piece.  A combined remainder
    # covers several pieces, so its weight is its piece count; this is a
    # descriptive average, never a per-piece split of the model targets.
    pieces = sum(observation.pieces for observation in observations)
    scaler = StandardScaler().fit(features)
    model = GammaRegressor(alpha=alpha, solver="lbfgs", max_iter=1_000, tol=1e-9)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(scaler.transform(features), targets)
    except ConvergenceWarning as error:
        raise ValueError("Gamma 拟合未收敛。请增大正则系数，或检查历史工时与工艺记录。") from error
    return Fit(
        scaler,
        model,
        fsum(targets) / pieces,
        features.min(axis=0),
        features.max(axis=0),
        tuple(observations),
    )
