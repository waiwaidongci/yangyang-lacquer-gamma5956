from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .settings import DATABASE_URL


class Base(DeclarativeBase):
    pass


engine = create_engine(DATABASE_URL, pool_pre_ping=True)
Session = sessionmaker(bind=engine, expire_on_commit=False)


@event.listens_for(engine, 'connect')
def configure_sqlite(connection, _):
    if engine.dialect.name == 'sqlite':
        connection.execute('PRAGMA foreign_keys = ON')


def begin_write(session):
    """Start a transaction that serializes writers.

    Ledger imports and reviews must not interleave: a backfill that discovers a
    combined-hours conflict has to be visible to a concurrent review (and vice
    versa) before either commits.  SQLite's ``BEGIN IMMEDIATE`` takes the write
    lock up front; other backends rely on their default isolation.
    """
    if session.get_bind().dialect.name == 'sqlite':
        if session.in_transaction():
            # End the read transaction opened by authentication so the write
            # lock can be taken up front instead of on first write.
            session.rollback()
        session.execute(text('BEGIN IMMEDIATE'))


def session_scope():
    with Session() as session:
        yield session
