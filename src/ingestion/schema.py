from pathlib import Path
from typing import Optional

from sqlalchemy import (
    Column,
    Engine,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    event,
    inspect,
)

from src.core.config import AppConfig, load_config
from src.core.logger import get_logger

logger = get_logger(__name__)

metadata = MetaData()

# ----------------------------------------------------------------------
# 1. Service Catalog (System Topology & Ownership)
# ----------------------------------------------------------------------
service_catalog_table = Table(
    "service_catalog",
    metadata,
    Column("affected_service", String(100), primary_key=True),
    Column("owner_team", String(100), nullable=False),
    Column("tier", String(20), nullable=False),
    Column("depends_on", Text, nullable=False),
    Column("runbook_link", String(255), nullable=False),
)

# ----------------------------------------------------------------------
# 2. Change Log (Deployments & Infrastructure Events)
# ----------------------------------------------------------------------
change_log_table = Table(
    "change_log",
    metadata,
    Column("change_id", String(50), primary_key=True),
    Column("deployed_at", String(32), nullable=False),
    Column(
        "affected_service",
        String(100),
        ForeignKey("service_catalog.affected_service", ondelete="RESTRICT"),
        nullable=False,
    ),
    Column("change_type", String(50), nullable=False),
    Column("summary", Text, nullable=False),
    Column("rollback_flag", Integer, nullable=False, default=0),
    Index("idx_changes_service_deployed", "affected_service", "deployed_at"),
)

# ----------------------------------------------------------------------
# 3. Primary Cleaned Tickets
# ----------------------------------------------------------------------
tickets_table = Table(
    "tickets",
    metadata,
    Column("ticket_id", String(50), primary_key=True),
    Column("created_at", String(32), nullable=False),
    Column("resolved_at", String(32), nullable=True),
    Column("priority", String(10), nullable=False),
    Column("category", String(50), nullable=False),
    Column(
        "affected_service",
        String(100),
        ForeignKey("service_catalog.affected_service", ondelete="RESTRICT"),
        nullable=False,
    ),
    Column("environment", String(20), nullable=False),
    Column("reporter_team", String(100), nullable=False),
    Column("assignment_group", String(100), nullable=False),
    Column("short_description", Text, nullable=False),
    Column("description", Text, nullable=False),
    Column("resolution_notes", Text, nullable=True),
    Column("status", String(30), nullable=False),
    Column(
        "related_change_id",
        String(50),
        ForeignKey("change_log.change_id", ondelete="SET NULL"),
        nullable=True,
    ),
    Column("duplicate_of", String(50), nullable=True),
    Column("is_created_at_imputed", Integer, nullable=False, default=0),
    Column("resolution_quality", String(20), nullable=False, default="valid"),
    Index("idx_tickets_service_created", "affected_service", "created_at"),
    Index("idx_tickets_priority_status", "priority", "status"),
    Index("idx_tickets_category", "category"),
)

# ----------------------------------------------------------------------
# 4. Duplicate Tickets Quarantine (Audit Table — Relaxed Types for Raw Rows)
# ----------------------------------------------------------------------
duplicate_tickets_table = Table(
    "duplicate_tickets",
    metadata,
    Column("quarantine_id", Integer, primary_key=True, autoincrement=True),
    Column("ticket_id", String(50), nullable=True),
    Column("created_at", String(64), nullable=True),
    Column("resolved_at", String(64), nullable=True),
    Column("priority", String(32), nullable=True),
    Column("category", String(64), nullable=True),
    Column("affected_service", String(128), nullable=True),
    Column("environment", String(32), nullable=True),
    Column("reporter_team", String(100), nullable=True),
    Column("assignment_group", String(100), nullable=True),
    Column("short_description", Text, nullable=True),
    Column("description", Text, nullable=True),
    Column("resolution_notes", Text, nullable=True),
    Column("status", String(32), nullable=True),
    Column("related_change_id", String(50), nullable=True),
    Column("duplicate_of", String(50), nullable=True),
    Column("quarantine_reason", String(50), nullable=False),
)

# ----------------------------------------------------------------------
# 5. Pre-Joined Enriched Read Layer (For RAG Indexer & Single-Ticket Lookup)
# ----------------------------------------------------------------------
tickets_enriched_table = Table(
    "tickets_enriched",
    metadata,
    Column("ticket_id", String(50), primary_key=True),
    Column("created_at", String(32), nullable=False),
    Column("resolved_at", String(32), nullable=True),
    Column("priority", String(10), nullable=False),
    Column("category", String(50), nullable=False),
    Column("affected_service", String(100), nullable=False),
    Column("environment", String(20), nullable=False),
    Column("reporter_team", String(100), nullable=False),
    Column("assignment_group", String(100), nullable=False),
    Column("short_description", Text, nullable=False),
    Column("description", Text, nullable=False),
    Column("resolution_notes", Text, nullable=True),
    Column("status", String(30), nullable=False),
    Column("related_change_id", String(50), nullable=True),
    Column("duplicate_of", String(50), nullable=True),
    Column("is_created_at_imputed", Integer, nullable=False, default=0),
    Column("resolution_quality", String(20), nullable=False, default="valid"),
    # Joined from service_catalog
    Column("owner_team", String(100), nullable=False),
    Column("tier", String(20), nullable=False),
    Column("depends_on", Text, nullable=False),
    Column("runbook_link", String(255), nullable=False),
    # Joined from change_log (when related_change_id is present)
    Column("related_change_deployed_at", String(32), nullable=True),
    Column("related_change_service", String(100), nullable=True),
    Column("related_change_type", String(50), nullable=True),
    Column("related_change_summary", Text, nullable=True),
    Column("related_change_rollback_flag", Integer, nullable=True),
    Index("idx_enriched_service_created", "affected_service", "created_at"),
)


class DatabaseManager:
    """Manages engine creation and dialect-agnostic DDL initialization."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.db_url: str = cfg.database.url
        self.engine: Engine = self._create_engine()

    def _create_engine(self) -> Engine:
        if self.db_url.startswith("sqlite:///"):
            db_file = Path(self.db_url.replace("sqlite:///", "", 1))
            db_file.parent.mkdir(parents=True, exist_ok=True)
            engine = create_engine(
                self.db_url,
                echo=self.cfg.database.echo,
                connect_args={"check_same_thread": False},
            )

            # Enforce SQLite foreign key constraints on every connection
            @event.listens_for(engine, "connect")
            def _enable_sqlite_fks(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON;")
                cursor.close()

            return engine

        # Production RDBMS (PostgreSQL, MySQL, SQL Server)
        return create_engine(
            self.db_url,
            echo=self.cfg.database.echo,
            pool_size=self.cfg.database.pool_size,
            max_overflow=self.cfg.database.max_overflow,
            pool_pre_ping=True,
        )

    def create_tables(self, drop_existing: bool = False) -> list[str]:
        """Create all tables and indexes idempotently."""
        if drop_existing:
            logger.warning("Dropping all existing tables before recreation...")
            metadata.drop_all(self.engine)

        metadata.create_all(self.engine)
        created = inspect(self.engine).get_table_names()
        logger.info(
            "Database schema initialized (%s) | tables=%s",
            self.engine.dialect.name,
            created,
        )
        return created


if __name__ == "__main__":
    config = load_config()
    db_mgr = DatabaseManager(config)
    db_mgr.create_tables(drop_existing=True)