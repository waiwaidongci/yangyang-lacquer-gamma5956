"""CSV contract and validation for closed and scheduled lacquer work orders.

The canonical ledger has nine columns.  Two optional trailing columns describe
batches that only recorded a combined drying-hours total for several pieces:

``piece_count`` (合并件数)
    Blank or ``1`` marks an ordinary, individually measured work order.  A
    value of two or more marks the single aggregate row of its group; its
    ``dry_hours`` — or an optional total column such as ``total_hours`` — is
    the combined total for that many pieces.

``group_id`` (合记组)
    Optional group name so late per-piece measurements can be tied back to the
    aggregate even when they use a different preparation batch.  When it is
    absent, the aggregate row's ``prep_batch`` names the group.
"""

from collections import defaultdict
from datetime import date
from math import isfinite
import re
from typing import Literal, TypedDict


class Row(TypedDict, total=False):
    id: str
    work_date: str
    prep_batch: str
    record_type: Literal["history", "planned"]
    film_um: float
    temperature_c: float
    humidity_pct: float
    planned_hours: float
    dry_hours: float | None
    group_id: str
    piece_count: int


FIELDS = {
    "id": "雕版工单号",
    "work_date": "补漆作业日期",
    "prep_batch": "配漆批次",
    "record_type": "记录类型",
    "film_um": "膜厚（µm）",
    "temperature_c": "温度（℃）",
    "humidity_pct": "相对湿度（%）",
    "planned_hours": "排班预留（小时）",
    "dry_hours": "干燥实测（小时）",
}
GROUP_FIELDS = {
    "group_id": "合记组",
    "piece_count": "合并件数",
    "total_hours": "合记总工时",
}
# Accepted aliases so ledgers exported under either naming convention load.
GROUP_ALIASES = {
    "group_id": (
        "group_id", "group", "group_key", "batch_group", "aggregate_id",
        "parent_id", "combined_group", "合记组", "合记批次",
    ),
    "piece_count": (
        "piece_count", "pieces", "piece_qty", "piece_num", "piece_total",
        "merged_pieces", "merged_orders", "combined_pieces", "combined_count",
        "order_count", "合并件数", "件数",
    ),
    "total_hours": (
        "total_hours", "combined_hours", "group_hours", "sum_hours",
        "dry_total", "total_dry_hours", "合记工时", "合计工时", "总工时",
    ),
}
GROUP_COLUMNS = tuple(alias for key in GROUP_ALIASES for alias in GROUP_ALIASES[key])
FEATURES = ("film_um", "temperature_c", "humidity_pct")
BASE_COLUMNS = tuple(FIELDS)
OPTIONAL_COLUMNS = tuple(GROUP_FIELDS)
BOUNDS = {
    "film_um": (10, 250),
    "temperature_c": (5, 40),
    "humidity_pct": (15, 95),
    "planned_hours": (0.01, 240),
    "dry_hours": (0.01, 240),
}
MAX_PIECES = 500
_IDENTIFIER = re.compile(r"[^\W_][\w.-]{0,63}")


def _identifier(value: object, label: str) -> str:
    if isinstance(value, str) and _IDENTIFIER.fullmatch(value.strip()):
        return value.strip()
    raise ValueError(f"{label}须以字母或数字开头，且只可使用字母、数字、下划线、点或连字符，最多 64 字符。")


def _optional_identifier(value: object, label: str) -> str | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _identifier(value, label)


def _work_date(value: object) -> str:
    if isinstance(value, str):
        text = value.strip()
        try:
            if date.fromisoformat(text).isoformat() == text:
                return text
        except ValueError:
            pass
    raise ValueError("补漆作业日期须为有效的 YYYY-MM-DD 日期。")


def _number(value: object, key: str) -> float:
    low, high = BOUNDS[key]
    try:
        valid_type = isinstance(value, (str, int, float)) and not isinstance(value, bool)
        number = float(value) if valid_type else float("nan")
    except (ValueError, OverflowError):
        number = float("nan")
    if not isfinite(number) or not low <= number <= high:
        raise ValueError(f"{FIELDS[key]}须为 {low:g} 至 {high:g} 之间的有限数字。")
    return number


def _piece_count(value: object) -> int:
    if value is None or (isinstance(value, str) and not value.strip()):
        return 1
    try:
        valid_type = isinstance(value, (str, int, float)) and not isinstance(value, bool)
        number = float(value) if valid_type else float("nan")
    except (ValueError, OverflowError):
        number = float("nan")
    if not isfinite(number) or not number.is_integer() or not 1 <= number <= MAX_PIECES:
        raise ValueError(f"{GROUP_FIELDS['piece_count']}须为 1 至 {MAX_PIECES} 之间的整数。")
    return int(number)


def _pick(row: dict, key: str):
    """Read an optional grouping field under any accepted alias."""
    present = [alias for alias in GROUP_ALIASES[key] if alias in row]
    if len(present) > 1:
        raise ValueError(f"{GROUP_FIELDS.get(key, '合记工时')}列重复填写（{'、'.join(present)}），请只保留一种列名。")
    return row[present[0]] if present else None


def _read(row: dict) -> Row:
    kind = row["record_type"].strip() if isinstance(row["record_type"], str) else None
    if kind not in ("history", "planned"):
        raise ValueError("记录类型须为 history（已完工）或 planned（待排班）。")
    actual = row["dry_hours"]
    if kind == "planned" and actual is not None and (not isinstance(actual, str) or actual.strip()):
        raise ValueError("待排班记录的干燥实测须留空。")
    group_id = _optional_identifier(_pick(row, "group_id"), GROUP_FIELDS["group_id"])
    pieces = _piece_count(_pick(row, "piece_count"))
    total = _pick(row, "total_hours")
    blank = total is None or (isinstance(total, str) and not total.strip())
    if kind == "planned" and (group_id is not None or pieces != 1 or not blank):
        raise ValueError("待排班记录不可填写合记组、合并件数或合记工时。")
    if kind == "history" and not blank:
        if pieces == 1:
            raise ValueError("只有合并件数大于 1 的合记记录可填写合记总工时。")
        if actual is not None and not (isinstance(actual, str) and not actual.strip()):
            raise ValueError("合记记录只能在一处填写总工时，请留空干燥实测或合记工时之一。")
        actual = total
    record = Row(
        id=_identifier(row["id"], FIELDS["id"]),
        work_date=_work_date(row["work_date"]),
        prep_batch=_identifier(row["prep_batch"], FIELDS["prep_batch"]),
        record_type=kind,
        film_um=_number(row["film_um"], "film_um"),
        temperature_c=_number(row["temperature_c"], "temperature_c"),
        humidity_pct=_number(row["humidity_pct"], "humidity_pct"),
        planned_hours=_number(row["planned_hours"], "planned_hours"),
        dry_hours=_number(actual, "dry_hours") if kind == "history" else None,
    )
    # Keep the historical nine-column shape unchanged for ordinary rows, so
    # existing ledgers, snapshots and checksums stay stable.
    if group_id is not None:
        record["group_id"] = group_id
    if pieces != 1:
        record["piece_count"] = pieces
    return record


def piece_count(row: Row) -> int:
    return row.get("piece_count", 1)


def is_aggregate(row: Row) -> bool:
    return piece_count(row) >= 2


def group_members(rows: list[Row]) -> dict[str, list[Row]]:
    """Resolve every history row to its combined-hours group, if any.

    An explicit ``group_id`` is authoritative.  A row without one joins the
    group of the aggregate record that shares its ``prep_batch``: a physical
    preparation batch may be used on more than one working day, so the batch
    ties late per-piece measurements back to the old combined record.  A batch
    that only has an unlabeled aggregate uses the batch number as the group
    name.  A labeled and an unlabeled aggregate in one batch is ambiguous; the
    import asks for one spelling instead of guessing.
    """
    prepared = [row for row in rows if row["record_type"] == "history"]
    explicit_by_batch: dict[str, set[str]] = defaultdict(set)
    unlabeled_batches: set[str] = set()
    for row in prepared:
        if not is_aggregate(row):
            continue
        group_id = row.get("group_id")
        if group_id is None:
            unlabeled_batches.add(row["prep_batch"])
        else:
            explicit_by_batch[row["prep_batch"]].add(group_id)

    ambiguous = unlabeled_batches & set(explicit_by_batch)
    if ambiguous:
        batch = sorted(ambiguous)[0]
        raise ValueError(
            f"配漆批次 {batch} 的合记工时既有未填合记组的记录，又指向合记组 "
            f"{'、'.join(sorted(explicit_by_batch[batch]))}，请只保留一种写法。"
        )
    # One physical preparation batch is one old batch, so it cannot carry two
    # separate combined totals: late measurements could not be attributed.
    multi = {batch: ids for batch, ids in explicit_by_batch.items() if len(ids) > 1}
    if multi:
        batch = sorted(multi)[0]
        raise ValueError(
            f"配漆批次 {batch} 的合记工时同时指向 {'、'.join(sorted(multi[batch]))}，"
            "一个配漆批次只能有一条合记工时记录。"
        )

    groups: dict[str, list[Row]] = defaultdict(list)
    for row in prepared:
        group_id = row.get("group_id")
        if group_id is None:
            candidates = explicit_by_batch.get(row["prep_batch"], set())
            if candidates:
                group_id = next(iter(candidates))
            elif row["prep_batch"] in unlabeled_batches:
                group_id = row["prep_batch"]
        if group_id is not None:
            groups[group_id].append(row)
    # A group is defined by its combined-hours record.  A label without that
    # record has no total to account for, so its measurements stay ordinary
    # per-piece observations.
    return {
        group_id: members
        for group_id, members in groups.items()
        if any(is_aggregate(row) for row in members)
    }


def group_registry_keys(group_id: str, members: list[Row]) -> tuple[str, ...]:
    """Stable keys that let a group's conflict survive ledger revisions.

    ``group:<id>`` matches a backfill that names the group explicitly;
    ``batch:<prep_batch>`` matches one that only reuses the batch of the
    combined record.  Only the aggregate row's batch is keyed, so a late
    measurement's unrelated batch never carries the conflict.
    """
    keys = [f"group:{group_id}"]
    keys.extend(
        "batch:" + row["prep_batch"]
        for row in members if is_aggregate(row)
    )
    return tuple(dict.fromkeys(keys))


def _validate_groups(rows: list[Row]) -> None:
    """Validate the accounting shape of each combined-hours group."""
    for group_id, members in group_members(rows).items():
        aggregates = [row for row in members if is_aggregate(row)]
        if len(aggregates) > 1:
            raise ValueError(f"合记组 {group_id} 只能有一条合记工时记录，请核对合并件数与工单号。")
        if aggregates:
            measured = sum(1 for row in members if not is_aggregate(row))
            if measured > piece_count(aggregates[0]):
                raise ValueError(
                    f"合记组 {group_id} 的逐件实测件数 {measured} 超过合并件数 "
                    f"{piece_count(aggregates[0])}，请核对合并件数。"
                )


def normalize_rows(rows: list[dict]) -> list[Row]:
    normalized = []
    seen = set()
    required = set(FIELDS)
    allowed = required | set(GROUP_COLUMNS)
    for line, row in enumerate(rows, start=2):
        if not isinstance(row, dict):
            raise ValueError(f"第 {line} 行须为一条工单记录。")
        keys = set(row.keys())
        if not required <= keys or not keys <= allowed:
            missing = "、".join(sorted(required - keys)) or "无"
            extra = "、".join(sorted(str(key) for key in keys - allowed)) or "无"
            raise ValueError(f"第 {line} 行字段不符（缺少 {missing}，多出 {extra}）。")
        try:
            record = _read(row)
        except ValueError as error:
            raise ValueError(f"第 {line} 行：{error}") from error
        if record["id"] in seen:
            raise ValueError(f"第 {line} 行工单号重复：{record['id']}。")
        seen.add(record["id"])
        normalized.append(record)

    _validate_groups(normalized)
    history = [row for row in normalized if row["record_type"] == "history"]
    dates = {row["work_date"] for row in history}
    if len(history) < 24 or len(dates) < 10:
        raise ValueError("至少需要 24 条已完工记录，且须覆盖至少 10 个作业日。")
    last_history_date = max(dates)
    for row in normalized:
        if row["record_type"] == "planned" and row["work_date"] <= last_history_date:
            raise ValueError(f"待排班工单 {row['id']} 的日期须晚于末个已完工作业日 {last_history_date}。")
    return normalized
