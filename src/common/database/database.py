"""对齐上游 `src/common/database/database.py`：SQLModel 引擎与会话入口。

上游该文件 253 行，除引擎与 `get_db_session()` 外还有一整套 schema 迁移
（`src/common/database/migrations/`，22 个版本脚本）。插件的数据库是新建的，
没有需要迁移的历史库，因此不复制迁移框架，只保留：

- 引擎与 PRAGMA（WAL、64MB cache、busy_timeout）；
- `SessionLocal`（`expire_on_commit=False`，会话关闭后实例仍可读属性）；
- `initialize_database()`：`create_all` 建表，幂等；
- `get_db_session()`。

数据库落在宿主分配的数据目录（`get_instance_root()`），不新建二级目录：上游的
`<实例>/data/MaiBot.db` 在插件里对应 `<插件数据目录>/MaiBot.db`。
"""

from contextlib import contextmanager
from sqlalchemy import event
from sqlalchemy.orm import sessionmaker
from sqlmodel import Session, create_engine
from typing import Generator
import threading

from ..logger import get_logger
from ..paths import get_instance_root

logger = get_logger("database")

_DB_FILE = get_instance_root() / "MaiBot.db"
DATABASE_URL = f"sqlite:///{_DB_FILE}"


engine = create_engine(
    DATABASE_URL,
    echo=False,
    connect_args={"check_same_thread": False},
    pool_pre_ping=True,
)


@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record) -> None:
    """为每个新的数据库连接设置 SQLite PRAGMA。

    必须绑到 `engine` 实例而不是 `Engine` 类：类级监听会对进程内所有
    SQLAlchemy 引擎生效，把宿主主库的 `busy_timeout` 一并改成 1 秒，
    导致宿主写库在正常并发下频繁报 `database is locked`。
    """
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA cache_size=-64000")  # 负值表示KB,64000KB = 64MB
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA busy_timeout=1000")  # 1秒超时
    cursor.close()


# `expire_on_commit=False` 让 commit 后已加载的属性仍可访问：插件有多处把 ORM
# 实例传给渲染层，会话关闭后再访问属性会抛 detached 错误。
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    class_=Session,
    expire_on_commit=False,
)

_db_initialized = False
_db_initialize_lock = threading.Lock()


def initialize_database() -> None:
    """建表。幂等，首次调用时导入模型以注册到 metadata。"""
    global _db_initialized
    if _db_initialized:
        return

    with _db_initialize_lock:
        if _db_initialized:
            return
        from . import database_model, sharing_models  # noqa: F401  注册模型

        database_model.DB_REGISTRY.metadata.create_all(engine)
        _db_initialized = True


@contextmanager
def get_db_session(auto_commit: bool = True) -> Generator[Session, None, None]:
    """数据库会话。退出时自动提交（`auto_commit=True`），异常时回滚。"""
    initialize_database()
    session = SessionLocal()
    try:
        yield session
        if auto_commit:
            session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
