import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    JSON,
    String,
    Text,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.core.database import Base

JSONVariant = JSON().with_variant(JSONB(), "postgresql")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Announcement(Base):
    """Stores original university announcements and classification/priority metadata."""

    __tablename__ = "announcements"
    __table_args__ = (
        CheckConstraint("source_type IN ('pdf', 'text')", name="ck_announcements_source_type"),
        CheckConstraint(
            "priority IN ('HIGH', 'MEDIUM', 'LOW')",
            name="ck_announcements_priority",
        ),
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_announcements_processing_status",
        ),
        CheckConstraint(
            "notice_scope IN ('university', 'department', 'class_section', 'placements')",
            name="ck_announcements_notice_scope",
        ),
        Index("ix_announcements_category_priority", "category", "priority"),
        Index("ix_announcements_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    file_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    category: Mapped[str] = mapped_column(
        String(100), nullable=False, default="General Announcements", index=True
    )
    priority: Mapped[str] = mapped_column(String(20), nullable=False, default="LOW", index=True)
    priority_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_type: Mapped[str] = mapped_column(String(20), nullable=False)
    processing_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pending", index=True
    )
    is_published: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default="true", index=True
    )
    notice_scope: Mapped[str] = mapped_column(
        String(30), nullable=False, default="university", server_default="university", index=True
    )
    target_department: Mapped[str | None] = mapped_column(String(150), nullable=True, index=True)
    community_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("communities.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    ai_summary: Mapped["AISummary | None"] = relationship(
        "AISummary",
        back_populates="announcement",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class AISummary(Base):
    """Stores structured AI-generated summary and extracted fields for an announcement."""

    __tablename__ = "ai_summaries"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    announcement_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("announcements.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    organization: Mapped[str | None] = mapped_column(String(255), nullable=True)
    event_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    target_audience: Mapped[list] = mapped_column(JSONVariant, nullable=False, default=list)
    short_summary: Mapped[str] = mapped_column(Text, nullable=False)
    detailed_summary: Mapped[str] = mapped_column(Text, nullable=False)
    main_purpose: Mapped[str] = mapped_column(Text, nullable=False)
    student_friendly_explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    important_points: Mapped[list] = mapped_column(JSONVariant, nullable=False, default=list)
    extracted_dates: Mapped[list] = mapped_column(JSONVariant, nullable=False, default=list)
    venue: Mapped[str | None] = mapped_column(String(500), nullable=True)
    timings: Mapped[str | None] = mapped_column(String(255), nullable=True)
    instructions: Mapped[list] = mapped_column(JSONVariant, nullable=False, default=list)
    required_actions: Mapped[list] = mapped_column(JSONVariant, nullable=False, default=list)
    contact_information: Mapped[list] = mapped_column(JSONVariant, nullable=False, default=list)
    missing_information: Mapped[list] = mapped_column(JSONVariant, nullable=False, default=list)
    ai_model: Mapped[str] = mapped_column(String(120), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    announcement: Mapped["Announcement"] = relationship(
        "Announcement",
        back_populates="ai_summary",
    )
