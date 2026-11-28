from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class GroupConflict(Base):
    """A combined-hours group whose total was found incompatible with measurements.

    The registry is monotonic: once a group is known conflicted it stays
    registered.  Any run that credited that group's combined hours is therefore
    stale forever — its export is suspended until it is recomputed from a ledger
    where the group is disabled and approved again.

    Keys are ``group:<id>`` and ``batch:<prep_batch>`` so a backfilled ledger is
    matched even when it only reuses the physical batch or names the group
    differently.
    """

    __tablename__ = 'group_conflicts'

    key: Mapped[str] = mapped_column(String(200), primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey('datasets.id'), index=True)
    detected_at: Mapped[str] = mapped_column(String(32))
