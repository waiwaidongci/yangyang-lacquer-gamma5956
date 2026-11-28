from fastapi import HTTPException
from sqlalchemy import select

from src.config.database import begin_write
from src.constants.workflow import Decision, RunStatus
from src.models.review import Review
from src.models.run import Run
from src.services import conflicts
from src.services.catalog import get_dataset
from src.utils.time import utc_stamp


def review_info(review, suspended=False):
    return {
        'run_id': review.run_id,
        'decision': review.decision,
        'note': review.note,
        'created_at': review.created_at,
        'export_suspended': suspended,
    }


def submit(session, run_id, payload, actor):
    actor_id = actor.id
    # Backfill and review are serialized by the write lock.  Before deciding, we
    # re-derive conflicts from the run's own ledger: a backfill may have been
    # imported without running analysis, and the review must still see it.
    with conflicts.LOCK:
        begin_write(session)
        try:
            run = session.scalar(select(Run).where(Run.id == run_id))
            if not run:
                raise LookupError('找不到运行')
            if run.status != RunStatus.COMPLETED or session.get(Review, run_id):
                raise HTTPException(409, '仅可复核一次，且计算必须成功完成')

            known = conflicts.register_rows(session, run.dataset_id, get_dataset(session, run.dataset_id).rows)
            if payload.decision == Decision.APPROVED and conflicts.stale(run, known):
                # Keep the newly registered conflicts, then refuse: approving a
                # stale estimate would let a suspended run resume by itself.
                session.commit()
                raise HTTPException(
                    409,
                    '该运行的估时使用了已停用合记工时的冲突组合，须用补录后的台账重算后再复核',
                )
            review = Review(run_id=run_id, reviewer_id=actor_id, decision=payload.decision,
                            note=payload.note, created_at=utc_stamp())
            session.add(review)
            session.commit()
        except Exception:
            session.rollback()
            raise
    return review_info(review)
