import os
import pandas as pd
from sqlalchemy import create_engine
import numpy as np

# =================配置区域=================
# 数据库连接配置
DB_USER = os.getenv("MIMICIV_DB_USER", "ubuntu")
DB_PASS = os.getenv("MIMICIV_DB_PASS")
DB_HOST = os.getenv("MIMICIV_DB_HOST", "/var/run/postgresql")
DB_PORT = os.getenv("MIMICIV_DB_PORT", "5432")
DB_NAME = os.getenv("MIMICIV_DB_NAME", "mimiciv")

def get_db_connection():
    """建立数据库连接"""
    if DB_HOST.startswith("/"):
        if DB_PASS:
            connection_string = f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@/{DB_NAME}?host={DB_HOST}"
        else:
            connection_string = f"postgresql+psycopg2://{DB_USER}@/{DB_NAME}?host={DB_HOST}"
    else:
        if DB_PASS:
            connection_string = f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
        else:
            connection_string = f"postgresql+psycopg2://{DB_USER}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

    engine = create_engine(connection_string)
    return engine
