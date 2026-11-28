"""Holdout scorecards and work orders for the next scheduling review.

The holdout is scored at measurement granularity: every individually measured
work order is one comparison.  A combined-hours record is not scored on its own
because its hours cover several unmeasured pieces and are never apportioned.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_gamma_deviance

from .groups import GroupAudit, audit_groups, group_members
from .model import Fit, Partition
from .records import FEATURES, FIELDS, Row, group_registry_keys, is_aggregate


@dataclass(frozen=True)
class Score:
    name: str
    mae: float
    gamma_deviance: float


def measured_rows(rows: list[Row]) -> list[Row]:
    """Individually measured history rows, the granularity used for scoring."""
    return [row for row in rows if row["record_type"] == "history" and not is_aggregate(row)]


def holdout_scores(measured: list[Row], fitted: Fit, predictions: list[float]) -> list[Score]:
    actual = [row["dry_hours"] for row in measured]
    comparators = (
        ("Gamma 回归", predictions),
        ("训练集平均干燥工时", [fitted.train_mean] * len(measured)),
        ("原排班预留工时", [row["planned_hours"] for row in measured]),
    )
    scores = []
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            for name, estimate in comparators:
                mae = float(mean_absolute_error(actual, estimate))
                deviance = float(mean_gamma_deviance(actual, estimate))
                scores.append(Score(name, mae, deviance))
    except FloatingPointError as error:
        raise ValueError("留出预测与实测的比例超出计算范围，请检查留出工艺记录。") from error
    return scores


def day_audit(split: Partition) -> list[dict]:
    subsets = {"training": split.train, "holdout": split.holdout, "excluded": split.excluded, "planned": split.planned}
    daily = {name: Counter(row["work_date"] for row in rows) for name, rows in subsets.items()}
    dates = sorted({day for counts in daily.values() for day in counts})
    return [{"work_date": day, **{name: counts[day] for name, counts in daily.items()}} for day in dates]


def planned_comparisons(planned: list[Row], fitted: Fit) -> list[dict]:
    rows = []
    for record, estimate in zip(planned, fitted.predict(planned), strict=True):
        flags = [
            FIELDS[key] for index, key in enumerate(FEATURES)
            if not fitted.feature_min[index] <= record[key] <= fitted.feature_max[index]
        ]
        gap = round(estimate - record["planned_hours"], 2) or 0.0
        rows.append({
            "id": record["id"],
            "work_date": record["work_date"],
            "prep_batch": record["prep_batch"],
            "planned_hours": record["planned_hours"],
            "estimated_hours": estimate,
            "gap_hours": gap,
            "plan_status": "复核预留" if gap > 0 else "预留覆盖估时",
            "extrapolated_features": "、".join(flags) if flags else "无",
        })
    return sorted(rows, key=lambda row: (-row["gap_hours"], row["work_date"], row["id"]))


def planned_batch_summary(planning: list[dict]) -> list[dict]:
    batches = defaultdict(list)
    for row in planning:
        batches[row["work_date"], row["prep_batch"]].append(row)
    return [
        {
            "work_date": day,
            "prep_batch": batch,
            "orders": len(rows),
            "over_plan": sum(row["gap_hours"] > 0 for row in rows),
            "largest_gap_hours": max(row["gap_hours"] for row in rows),
            "first_order": rows[0]["id"],
        }
        for (day, batch), rows in sorted(batches.items())
    ]


SIDE_LABELS = {"training": "训练", "holdout": "留出", "excluded": "隔离"}


def split_sides(split: Partition) -> dict[str, str]:
    """Assign each combined group to the single side that holds all its records."""
    sides: dict[str, str] = {}
    for side, rows in (("training", split.train), ("holdout", split.holdout), ("excluded", split.excluded)):
        for group_id in group_members(rows):
            sides.setdefault(group_id, side)
    return sides


def group_audit_rows(history: list[Row], sides: dict[str, str]) -> list[dict]:
    rows = []
    for audit in audit_groups(history):
        side = sides.get(audit.group_id, "无")
        row = audit.table_row()
        row["side"] = SIDE_LABELS.get(side, "无")
        # Only a training-side group has its remainder credited in the fit; a
        # held-out group keeps its remainder out of the model by design.
        row["used_combined"] = "是" if side == "training" and audit.used_combined else "否"
        rows.append(row)
    return rows


def group_usage(audits: list[GroupAudit], sides: dict[str, str], membership: dict[str, list[Row]]) -> dict:
    """Which groups' combined hours entered the fit, and which were disabled.

    Only a training-side group can have its combined remainder enter the model,
    so only those groups can make a later conflict invalidate the estimates.
    """
    used = sorted(a.group_id for a in audits if sides.get(a.group_id) == "training" and a.used_combined)
    conflicted = sorted(a.group_id for a in audits if a.conflicted)
    disabled = sorted(a.group_id for a in audits if a.status == "合记停用")
    used_keys: list[str] = []
    conflicted_keys: list[str] = []
    for audit in audits:
        keys = group_registry_keys(audit.group_id, membership[audit.group_id])
        if sides.get(audit.group_id) == "training" and audit.used_combined:
            used_keys.extend(keys)
        if audit.conflicted:
            conflicted_keys.extend(keys)
    return {
        "group_count": len(audits),
        "used": used,
        "used_keys": sorted(dict.fromkeys(used_keys)),
        "conflicted": conflicted,
        "conflicted_keys": sorted(dict.fromkeys(conflicted_keys)),
        "disabled": disabled,
    }
