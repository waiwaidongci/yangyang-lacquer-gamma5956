"""Combined-hours accounting and the observations that enter the model.

Some older batches only recorded the sum of drying hours for several touch-up
pieces.  Late per-piece measurements arrive afterwards as their own work
orders.  The combined total is never split evenly across pieces:

* every per-piece measurement is its own observation;
* the combined record remains one observation whose target is
  ``total - measured`` — the hours attributable to the pieces still unmeasured;
* if pieces remain but no positive remainder is left, the combined hours of
  that group are disabled and only the per-piece measurements are kept.

A group is named by an explicit ``group_id``.  When that column is absent, the
aggregate row's ``prep_batch`` names the group: an old batch is exactly a
physical preparation batch whose pieces share one combined record.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import fsum

from .records import FEATURES, Row, group_members, is_aggregate, piece_count


@dataclass(frozen=True)
class Observation:
    """One processed outcome: a single piece, or the remaining part of a batch."""

    row: Row
    target: float
    pieces: int
    kind: str  # "piece" or "combined"
    group_id: str | None = None

    @property
    def features(self) -> tuple:
        return tuple(self.row[key] for key in FEATURES)


@dataclass(frozen=True)
class GroupAudit:
    group_id: str
    source_order: str
    prep_batch: str
    combined_pieces: int
    total_hours: float | None
    measured_orders: int
    measured_hours: float
    remaining_orders: int
    remaining_hours: float | None
    status: str
    conflicted: bool

    @property
    def used_combined(self) -> bool:
        """Whether a positive remainder exists and could enter a training fit."""
        return self.status == "合记启用"

    def table_row(self) -> dict:
        return {
            "group_id": self.group_id,
            "source_order": self.source_order,
            "prep_batch": self.prep_batch,
            "combined_pieces": self.combined_pieces,
            "total_hours": self.total_hours,
            "measured_orders": self.measured_orders,
            "measured_hours": self.measured_hours,
            "remaining_orders": self.remaining_orders,
            "remaining_hours": self.remaining_hours,
            "used_combined": "是" if self.used_combined else "否",
            "group_status": self.status,
        }


def _piece_observation(row: Row) -> Observation:
    return Observation(row=row, target=row["dry_hours"], pieces=1, kind="piece")


def _aggregate_row(members: list[Row]) -> Row | None:
    for row in members:
        if is_aggregate(row):
            return row
    return None


def evaluate_group(group_id: str, members: list[Row]) -> tuple[list[Observation], GroupAudit]:
    pieces = sorted(
        (row for row in members if not is_aggregate(row)),
        key=lambda row: (row["work_date"], row["id"]),
    )
    aggregate = _aggregate_row(members)
    observations = [_piece_observation(row) for row in pieces]
    measured_hours = fsum(row["dry_hours"] for row in pieces)

    if aggregate is None:
        audit = GroupAudit(
            group_id=group_id,
            source_order=pieces[0]["id"],
            prep_batch=pieces[0]["prep_batch"],
            combined_pieces=0,
            total_hours=None,
            measured_orders=len(pieces),
            measured_hours=measured_hours,
            remaining_orders=0,
            remaining_hours=None,
            status="逐件实测",
            conflicted=False,
        )
        return observations, audit

    total_hours = aggregate["dry_hours"]
    remaining_orders = max(piece_count(aggregate) - len(pieces), 0)
    remaining_hours = total_hours - measured_hours
    status = "逐件已齐"
    conflicted = False
    if remaining_orders > 0:
        if remaining_hours > 0:
            observations.append(Observation(
                row=aggregate,
                target=remaining_hours,
                pieces=remaining_orders,
                kind="combined",
                group_id=group_id,
            ))
            status = "合记启用"
        else:
            # Pieces remain but no positive hours can be left for them: the
            # combined total conflicts with the measurements.  Disable this
            # group's combined hours and keep the per-piece measurements.
            status = "合记停用"
            conflicted = True

    audit = GroupAudit(
        group_id=group_id,
        source_order=aggregate["id"],
        prep_batch=aggregate["prep_batch"],
        combined_pieces=piece_count(aggregate),
        total_hours=total_hours,
        measured_orders=len(pieces),
        measured_hours=measured_hours,
        remaining_orders=remaining_orders,
        remaining_hours=remaining_hours,
        status=status,
        conflicted=conflicted,
    )
    return observations, audit


def observations_for(rows: list[Row]) -> list[Observation]:
    """Model observations for one partition; groups stay whole, nothing is apportioned."""
    membership = group_members(rows)
    grouped_ids = {row["id"] for members in membership.values() for row in members}
    observations = [
        _piece_observation(row)
        for row in rows
        if row["record_type"] == "history" and row["id"] not in grouped_ids
    ]
    for group_id, members in membership.items():
        group_observations, _ = evaluate_group(group_id, members)
        observations.extend(group_observations)
    return sorted(observations, key=lambda item: (item.row["work_date"], item.row["id"]))


def audit_groups(rows: list[Row]) -> list[GroupAudit]:
    membership = group_members(rows)
    audits = [evaluate_group(group_id, members)[1] for group_id, members in membership.items()]
    return sorted(audits, key=lambda audit: audit.group_id)

