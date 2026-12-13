
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from app.core.config import settings

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True
)
def check_database():
    try:
        with engine.connect() as connection:
            print("connected to database")
        return True
    except SQLAlchemyError:
        return False
def get_connection():
    if check_database():
        conn = engine.connect()
        return conn
