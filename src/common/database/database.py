"""对齐上游 `src/common/database/database.py`：SQLModel 引擎与会话入口。

上游该文件 253 行，除引擎与 `get_db_session()` 外还有一整套 schema 迁移
（`src/common/database/migrations/`，22 个版本脚本）。插件的数据库是新建的，
没有需要迁移的历史库，因此不复制迁移框架，只保留：

- 引擎与 PRAGMA（WAL、64MB cache、busy_timeout）；
- `SessionLocal`（`expire_on_commit=False`，会话关闭后实例仍可读属性）；
- `initialize_database()`：`create_all` 建表，补齐运行期索引，幂等；
- `get_db_session()`。

数据库落在宿主分配的数据目录（`get_instance_root()`），不新建二级目录：上游的
`<实例>/data/MaiBot.db` 在插件里对应 `<插件数据目录>/MaiBot.db`。
"""

from contextlib import contextmanager
from sqlite3 import Connection as SQLite3Connection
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


# 连接数据库
engine = create_engine(
    DATABASE_URL,
    echo=False,
    connect_args={"check_same_thread": False},
    pool_pre_ping=True,
)

@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_connection: SQLite3Connection, connection_record) -> None:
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


# 创建会话工厂（使用 sqlmodel.Session）
# 说明: 设置 expire_on_commit=False，避免在 with get_db_session() 块自动 commit 时，
# 已加载到内存中的 ORM 实例属性被标记为过期。否则会话关闭后实例进入 detached 状态，
# 任何属性访问都会触发刷新而抛出
# "Instance ... is not bound to a Session; attribute refresh operation cannot proceed".
# 当前数据库模型不包含 SQLAlchemy Relationship，因此不会引入 lazy-load 副作用。
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    class_=Session,
    expire_on_commit=False,
)

_db_initialized = False
_db_initialize_lock = threading.Lock()


_RUNTIME_PERFORMANCE_INDEXES = (
    (
        "ix_jargons_status_count_id",
        "CREATE INDEX IF NOT EXISTS ix_jargons_status_count_id "
        "ON jargons (is_jargon, count DESC, id DESC)",
    ),
    (
        "ix_jargons_global_count_id",
        "CREATE INDEX IF NOT EXISTS ix_jargons_global_count_id "
        "ON jargons (is_global, count DESC, id DESC)",
    ),
    (
        "ix_jargons_complete_count_id",
        "CREATE INDEX IF NOT EXISTS ix_jargons_complete_count_id "
        "ON jargons (is_complete, count DESC, id DESC)",
    ),
    # WebUI 按聊天流取最新一条消息（聊天流列表、时间线等）依赖该组合索引；
    # 只有 session_id 单列索引时，每组取 max(timestamp) 仍要扫全部行
    (
        "ix_mai_messages_session_id_timestamp",
        "CREATE INDEX IF NOT EXISTS ix_mai_messages_session_id_timestamp "
        "ON mai_messages (session_id, timestamp DESC)",
    ),
    # 统计优先使用实际接收时间，历史及出站消息使用上游时间。
    # 单列时间索引无法用于 COALESCE 的范围查询，需与统计查询匹配的表达式索引。
    (
        "ix_mai_messages_statistics_time",
        "CREATE INDEX IF NOT EXISTS ix_mai_messages_statistics_time "
        "ON mai_messages (COALESCE(received_at, timestamp))",
    ),
)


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
        with engine.begin() as connection:
            for index_name, statement in _RUNTIME_PERFORMANCE_INDEXES:
                connection.exec_driver_sql(statement)
                logger.debug(f"数据库运行期性能索引已检查：{index_name}")
        _db_initialized = True


@contextmanager
def get_db_session(auto_commit: bool = True) -> Generator[Session, None, None]:
    """
    获取数据库会话的上下文管理器 (推荐使用,自动提交)。

    Examples:
    ----
    .. code-block:: python
        # 方式1: 自动提交 (推荐 - 默认行为)
        with get_db_session() as session:
            user = User(name="张三", age=25)
            session.add(user)
            # 退出时自动 commit,无需手动调用

        # 方式2: 手动控制事务 (高级用法)
        with get_db_session(auto_commit=False) as session:
            user1 = User(name="张三", age=25)
            user2 = User(name="李四", age=30)
            session.add_all([user1, user2])
            session.commit()  # 手动提交

    Args:
        auto_commit (bool): 是否在退出上下文时自动提交（默认: True）。

    Yields:
        Session: SQLAlchemy 数据库会话

    注意:
        - 会话会在退出上下文时自动关闭
        - 如果发生异常，会自动回滚事务
        - auto_commit=True 时,成功执行完会自动提交
        - auto_commit=False 时,需要手动调用 session.commit()
    """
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
