"""Registry of combined-hours groups whose total conflicts with measurements.

A conflict is discovered when late per-piece measurements leave pieces
unmeasured but no positive remainder of the combined total.  Once a group is
known to be conflicted, any estimate that credited that group's combined hours
is stale: its export stays suspended until it is recomputed from a ledger that
includes the backfill and approved again.

The registry is monotonic.  Keys are ``group:<id>`` plus ``batch:<prep_batch>``
so a backfilled ledger is matched even if it names the group differently.  A
physical preparation batch has one global identifier, so keying by batch
correctly links successive ledger versions.
"""

from datetime import datetime, timezone
from threading import RLock

from sqlalchemy import select

from src.domain.groups import audit_groups
from src.domain.records import Row, group_members, group_registry_keys
from src.models.group_conflict import GroupConflict

# Serializes backfill registration, review and export checks inside one process.
# The export gate re-reads the registry anyway, so a request that slips past this
# lock can never un-suspend a stale estimate.
LOCK = RLock()


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def keys_for_rows(rows: list[Row]) -> set[str]:
    """Registry keys of every combined group in ``rows`` whose total is invalid."""
    membership = group_members(rows)
    keys: set[str] = set()
    for audit in audit_groups(rows):
        if audit.conflicted:
            keys.update(group_registry_keys(audit.group_id, membership[audit.group_id]))
    return keys


def register_keys(session, dataset_id: int, keys) -> None:
    """Persist conflict keys; the registry only ever grows."""
    for key in sorted(set(keys)):
        if session.get(GroupConflict, key) is None:
            session.add(GroupConflict(key=key, dataset_id=dataset_id, detected_at=stamp()))


def register_rows(session, dataset_id: int, rows) -> set[str]:
    """Register every conflict a ledger version exposes and return all keys."""
    register_keys(session, dataset_id, keys_for_rows(rows))
    return known_keys(session)


def known_keys(session) -> set[str]:
    return set(session.scalars(select(GroupConflict.key)))


def used_keys(run) -> set[str]:
    return set(getattr(run, "used_group_keys", None) or ())


def stale(run, known: set[str]) -> bool:
    """Whether a run credited combined hours that are now known to conflict.

    A run computed from the conflicted ledger disables that group, so its key
    never appears in ``used_keys``.  A run that credited the group therefore
    came from an earlier ledger version and its estimates are stale.
    """
    return bool(used_keys(run) & known)
