import math

from fastapi import HTTPException
from sqlalchemy import select

from src.config.database import begin_write
from src.constants.workflow import Decision, Role, RunStatus
from src.domain.project import SPEC
from src.models.review import Review
from src.models.run import Run
from src.services import conflicts
from src.services.catalog import get_dataset
from src.services.execution import calculate
from src.utils.time import utc_stamp


def run_info(run, review, suspended=False):
    fields = ('id', 'label', 'dataset_id', 'created_at', 'status', 'settings')
    return {
        **{key: getattr(run, key) for key in fields},
        'decision': review.decision if review else None,
        'export_suspended': suspended,
    }


def is_suspended(session, run):
    """Whether a run's estimates depended on a combined group now known invalid."""
    return conflicts.stale(run, conflicts.known_keys(session))


def list_runs(session, actor):
    known = conflicts.known_keys(session)
    statement = select(Run, Review).outerjoin(Review, Run.id == Review.run_id).order_by(Run.id.desc()).limit(100)
    if actor.role == Role.VIEWER:
        statement = statement.where(Review.decision == Decision.APPROVED)
    return [run_info(run, review, conflicts.stale(run, known)) for run, review in session.execute(statement)]


def get_run(session, run_id, actor):
    run = session.get(Run, run_id)
    review = session.get(Review, run_id)
    if run is None or (actor.role == Role.VIEWER and (not review or review.decision != Decision.APPROVED)):
        raise LookupError('找不到可查看的运行')
    return run, review


def validate_settings(settings):
    parameters = {item['key']: item for item in SPEC['settings']}
    if settings.keys() - parameters.keys():
        raise ValueError('存在本项目未定义的运行参数')
    checked = {}
    for key, parameter in parameters.items():
        value = settings.get(key, parameter['default'])
        if not math.isfinite(value) or not parameter['min'] <= value <= parameter['max']:
            raise ValueError(f"{parameter['label']}超出范围")
        if parameter['step'] == 1 and value != int(value):
            raise ValueError(f"{parameter['label']}必须是整数")
        checked[key] = int(value) if parameter['step'] == 1 else value
    return checked


def create_run(session, payload, actor):
    actor_id = actor.id
    settings = validate_settings(payload.settings)
    created_at = utc_stamp()

    # Read the ledger and register any conflict it exposes inside one write
    # transaction.  A stored ledger version is immutable, so the snapshot cannot
    # change under the calculation that follows.
    with conflicts.LOCK:
        begin_write(session)
        try:
            dataset = get_dataset(session, payload.dataset_id)
            dataset_id = dataset.id
            rows = dataset.rows
            conflicts.register_keys(session, dataset_id, conflicts.keys_for_rows(rows))
            session.commit()
        except Exception:
            session.rollback()
            raise

    try:
        result, error = calculate(rows, settings)
        used_keys = result['group_usage']['used_keys'] if result else []

        with conflicts.LOCK:
            begin_write(session)
            run = Run(label=payload.label, dataset_id=dataset_id, created_by=actor_id,
                      created_at=created_at, settings=settings, result=result, error=error,
                      status=RunStatus.FAILED if error is not None else RunStatus.COMPLETED,
                      used_group_keys=used_keys)
            session.add(run)
            session.commit()
            known_now = conflicts.known_keys(session)
    except Exception:
        session.rollback()
        raise
    # A backfill that committed while the model was fitting invalidates the
    # estimate immediately, even though the fit itself completed.
    return run_info(run, None, conflicts.stale(run, known_now))


def export_table(session, run_id, key, actor):
    # Re-read the conflict registry under the write lock so a backfill that
    # commits concurrently can never let a stale estimate through.
    with conflicts.LOCK:
        begin_write(session)
        try:
            run, review = get_run(session, run_id, actor)
            suspended = is_suspended(session, run)
            decision = review.decision if review else None
            table = next((item for item in (run.result or {}).get('tables', []) if item['key'] == key), None)
        finally:
            session.rollback()
    if suspended:
        raise HTTPException(409, '该运行的估时使用了已停用合记工时的冲突组合，请用补录后的台账重算并重新复核后再导出')
    if decision != Decision.APPROVED:
        raise HTTPException(409, '复核通过后可下载正式 CSV')
    if table is None:
        raise LookupError('找不到结果表')
    return table
