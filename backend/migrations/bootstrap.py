from sqlalchemy import inspect, text

from src.config.database import Base, engine
from src.models import account, dataset, group_conflict, review, run  # noqa: F401

# Columns added after the first deployment.  ``create_all`` does not alter an
# existing table, so a persisted SQLite volume needs these statements once.
_ADDED_COLUMNS = {
    'analysis_runs': {
        'used_group_keys': "JSON NOT NULL DEFAULT '[]'",
    },
}


def _upgrade_columns():
    if engine.dialect.name != 'sqlite':
        return
    inspector = inspect(engine)
    with engine.begin() as connection:
        for table, columns in _ADDED_COLUMNS.items():
            if not inspector.has_table(table):
                continue
            present = {column['name'] for column in inspector.get_columns(table)}
            for name, ddl in columns.items():
                if name not in present:
                    connection.execute(text(f'ALTER TABLE {table} ADD COLUMN {name} {ddl}'))


def bootstrap():
    Base.metadata.create_all(engine)
    _upgrade_columns()
