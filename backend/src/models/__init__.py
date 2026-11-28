"""Register all SQLAlchemy tables in every entry point using this package."""

from .account import Account
from .dataset import Dataset
from .group_conflict import GroupConflict
from .review import Review
from .run import Run

__all__ = ['Account', 'Dataset', 'GroupConflict', 'Review', 'Run']
