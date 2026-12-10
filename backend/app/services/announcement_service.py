import math
from datetime import date, datetime, time, timezone
from uuid import UUID
from fastapi import HTTPException, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, joinedload
from app.core.security import compute_content_hash
from app.models.announcement import AISummary, Announcement
from app.models.community import CommunityMembership, User
from app.schemas.announcement import (
    ANNOUNCEMENT_CATEGORIES,
    AnnouncementAdminUpdate,
    AnnouncementListResponse,
    CategoryCount,
    DashboardStatisticsResponse,
    PriorityCount,
    UpcomingDeadlineItem,
)
from app.services.ai_service import AIServiceError, analyze_announcement_with_ai


def _derive_fallback_title(text: str, filename: str | None = None) -> str:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if len(first_line) >= 5:
        return first_line[:140]
    if filename:
        return filename[:140]
    return "University Announcement"


def check_duplicate_announcement(db: Session, text: str) -> Announcement | None:
    content_hash = compute_content_hash(text)
    stmt = select(Announcement).where(Announcement.content_hash == content_hash)
    return db.execute(stmt).scalar_one_or_none()


def create_announcement_record(
    db: Session,
    *,
    original_text: str,
    source_type: str,
    title: str | None = None,
    original_filename: str | None = None,
    is_published: bool = True,
    notice_scope: str = "university",
    target_department: str | None = None,
    community_id: UUID | None = None,
) -> Announcement:
    existing = check_duplicate_announcement(db, original_text)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Duplicate announcement detected (existing ID: {existing.id}).",
        )

    resolved_title = (title or "").strip() or _derive_fallback_title(
        original_text, original_filename
    )
    record = Announcement(
        title=resolved_title[:500],
        original_text=original_text,
        original_filename=original_filename,
        category="General Announcements",
        priority="LOW",
        source_type=source_type,
        processing_status="pending",
        is_published=is_published,
        notice_scope=notice_scope,
        target_department=target_department,
        community_id=community_id,
        content_hash=compute_content_hash(original_text),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def run_ai_summarization(db: Session, announcement: Announcement) -> Announcement:
    announcement.processing_status = "processing"
    db.commit()

    try:
        ai_output, model_label = analyze_announcement_with_ai(announcement.original_text)
    except AIServiceError as exc:
        announcement.processing_status = "failed"
        db.commit()
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    announcement.title = ai_output.title
    announcement.category = ai_output.category
    announcement.priority = ai_output.priority
    announcement.priority_reason = ai_output.priority_reason
    announcement.processing_status = "completed"
    if announcement.notice_scope == "university" and ai_output.category == "Placements":
        announcement.notice_scope = "placements"

    serialized_dates = [d.model_dump() for d in ai_output.important_dates]

    if announcement.ai_summary is None:
        summary = AISummary(
            announcement_id=announcement.id,
            organization=ai_output.organization,
            event_name=ai_output.event_name,
            target_audience=ai_output.target_audience,
            short_summary=ai_output.short_summary,
            detailed_summary=ai_output.detailed_summary,
            main_purpose=ai_output.main_purpose,
            student_friendly_explanation=ai_output.student_friendly_explanation,
            important_points=ai_output.important_points,
            extracted_dates=serialized_dates,
            venue=ai_output.venue,
            timings=ai_output.timings,
            instructions=ai_output.instructions,
            required_actions=ai_output.required_actions,
            contact_information=ai_output.contact_information,
            missing_information=ai_output.missing_information,
            ai_model=model_label,
        )
        db.add(summary)
    else:
        summary = announcement.ai_summary
        summary.organization = ai_output.organization
        summary.event_name = ai_output.event_name
        summary.target_audience = ai_output.target_audience
        summary.short_summary = ai_output.short_summary
        summary.detailed_summary = ai_output.detailed_summary
        summary.main_purpose = ai_output.main_purpose
        summary.student_friendly_explanation = ai_output.student_friendly_explanation
        summary.important_points = ai_output.important_points
        summary.extracted_dates = serialized_dates
        summary.venue = ai_output.venue
        summary.timings = ai_output.timings
        summary.instructions = ai_output.instructions
        summary.required_actions = ai_output.required_actions
        summary.contact_information = ai_output.contact_information
        summary.missing_information = ai_output.missing_information
        summary.ai_model = model_label

    db.commit()
    refreshed = get_announcement_by_id(db, announcement.id)
    try:
        from app.api.v1.calendar import auto_sync_announcement_for_google_users

        auto_sync_announcement_for_google_users(db, refreshed)
    except Exception:
        pass
    return refreshed


def get_announcement_by_id(db: Session, announcement_id: UUID) -> Announcement:
    stmt = (
        select(Announcement)
        .options(joinedload(Announcement.ai_summary))
        .where(Announcement.id == announcement_id)
    )
    record = db.execute(stmt).scalar_one_or_none()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Announcement not found.",
        )
    return record


def list_announcements(
    db: Session,
    *,
    page: int = 1,
    page_size: int = 10,
    category: str | None = None,
    priority: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    q: str | None = None,
    include_drafts: bool = False,
    community_id: UUID | None = None,
    scope: str | None = None,
    current_user: User | None = None,
) -> AnnouncementListResponse:
    stmt = (
        select(Announcement)
        .outerjoin(AISummary, AISummary.announcement_id == Announcement.id)
        .options(joinedload(Announcement.ai_summary))
    )

    if community_id is not None:
        stmt = stmt.where(Announcement.community_id == community_id)
    elif scope == "communities":
        if current_user is None:
            return AnnouncementListResponse(
                items=[], total=0, page=page, page_size=page_size, total_pages=1
            )
        approved_ids = list(
            db.execute(
                select(CommunityMembership.community_id).where(
                    CommunityMembership.user_id == current_user.id,
                    CommunityMembership.status == "approved",
                )
            )
            .scalars()
            .all()
        )
        if not approved_ids:
            return AnnouncementListResponse(
                items=[], total=0, page=page, page_size=page_size, total_pages=1
            )
        stmt = stmt.where(Announcement.community_id.in_(approved_ids))
    else:
        stmt = stmt.where(Announcement.community_id.is_(None))
        if scope == "placements":
            stmt = stmt.where(
                (Announcement.notice_scope == "placements")
                | (Announcement.category == "Placements")
            )
        elif scope in ("university", "department", "class_section"):
            stmt = stmt.where(Announcement.notice_scope == scope)
            if (
                scope in ("department", "class_section")
                and current_user is not None
                and current_user.department
                and current_user.role in ("student", "community_admin", "dept_admin")
            ):
                stmt = stmt.where(
                    (Announcement.target_department.is_(None))
                    | (Announcement.target_department == current_user.department)
                )

    if (
        include_drafts
        and current_user is not None
        and current_user.role == "dept_admin"
        and current_user.department
        and community_id is None
    ):
        stmt = stmt.where(Announcement.target_department == current_user.department)

    if not include_drafts:
        stmt = stmt.where(Announcement.is_published.is_(True))

    if category:
        stmt = stmt.where(Announcement.category == category)
    if priority:
        stmt = stmt.where(Announcement.priority == priority.upper())
    if date_from:
        start_dt = datetime.combine(date_from, time.min, tzinfo=timezone.utc)
        stmt = stmt.where(Announcement.created_at >= start_dt)
    if date_to:
        end_dt = datetime.combine(date_to, time.max, tzinfo=timezone.utc)
        stmt = stmt.where(Announcement.created_at <= end_dt)
    if q and q.strip():
        pattern = f"%{q.strip()}%"
        stmt = stmt.where(
            or_(
                Announcement.title.ilike(pattern),
                Announcement.original_text.ilike(pattern),
                AISummary.short_summary.ilike(pattern),
                AISummary.detailed_summary.ilike(pattern),
            )
        )

    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = db.execute(count_stmt).scalar_one()

    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    offset = (page - 1) * page_size
    items = (
        db.execute(stmt.order_by(Announcement.created_at.desc()).offset(offset).limit(page_size))
        .unique()
        .scalars()
        .all()
    )

    return AnnouncementListResponse(
        items=list(items),
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


def update_announcement_admin(
    db: Session, announcement_id: UUID, payload: AnnouncementAdminUpdate
) -> Announcement:
    record = get_announcement_by_id(db, announcement_id)
    if payload.category is not None:
        record.category = payload.category
    if payload.priority is not None:
        record.priority = payload.priority
    if payload.priority_reason is not None:
        record.priority_reason = payload.priority_reason
    if payload.is_published is not None:
        record.is_published = payload.is_published
    if payload.notice_scope is not None:
        record.notice_scope = payload.notice_scope
    db.commit()
    return get_announcement_by_id(db, announcement_id)


def delete_announcement(db: Session, announcement_id: UUID) -> None:
    record = get_announcement_by_id(db, announcement_id)
    db.delete(record)
    db.commit()


def get_dashboard_statistics(db: Session) -> DashboardStatisticsResponse:
    published_filter = (Announcement.is_published.is_(True)) & (Announcement.community_id.is_(None))
    total = db.execute(select(func.count(Announcement.id)).where(published_filter)).scalar_one()
    completed = db.execute(
        select(func.count(Announcement.id)).where(
            published_filter, Announcement.processing_status == "completed"
        )
    ).scalar_one()

    priority_rows = db.execute(
        select(Announcement.priority, func.count(Announcement.id))
        .where(published_filter)
        .group_by(Announcement.priority)
    ).all()
    priority_map = {row[0]: row[1] for row in priority_rows}

    category_rows = db.execute(
        select(Announcement.category, func.count(Announcement.id))
        .where(published_filter)
        .group_by(Announcement.category)
    ).all()
    category_map = {row[0]: row[1] for row in category_rows}

    deadlines = get_upcoming_deadlines(db, limit=100)

    return DashboardStatisticsResponse(
        total_announcements=total,
        high_priority_count=priority_map.get("HIGH", 0),
        medium_priority_count=priority_map.get("MEDIUM", 0),
        low_priority_count=priority_map.get("LOW", 0),
        completed_count=completed,
        upcoming_deadlines_count=len(deadlines),
        categories=[
            CategoryCount(category=cat, count=category_map[cat])
            for cat in ANNOUNCEMENT_CATEGORIES
            if category_map.get(cat, 0) > 0
        ],
        priorities=[
            PriorityCount(priority=p, count=priority_map.get(p, 0))
            for p in ("HIGH", "MEDIUM", "LOW")
        ],
    )


def get_recent_announcements(db: Session, limit: int = 5) -> list[Announcement]:
    stmt = (
        select(Announcement)
        .options(joinedload(Announcement.ai_summary))
        .where(Announcement.is_published.is_(True), Announcement.community_id.is_(None))
        .order_by(Announcement.created_at.desc())
        .limit(limit)
    )
    return list(db.execute(stmt).unique().scalars().all())


def get_upcoming_deadlines(db: Session, limit: int = 8) -> list[UpcomingDeadlineItem]:
    stmt = (
        select(Announcement)
        .options(joinedload(Announcement.ai_summary))
        .join(AISummary, AISummary.announcement_id == Announcement.id)
        .where(Announcement.is_published.is_(True), Announcement.community_id.is_(None))
        .order_by(Announcement.created_at.desc())
        .limit(100)
    )
    announcements = db.execute(stmt).unique().scalars().all()

    today_iso = date.today().isoformat()
    deadlines: list[UpcomingDeadlineItem] = []

    for ann in announcements:
        if not ann.ai_summary or not ann.ai_summary.extracted_dates:
            continue
        for item in ann.ai_summary.extracted_dates:
            date_type = item.get("date_type", "other")
            if date_type == "circular_date":
                continue
            iso_val = item.get("iso_date")
            if iso_val and iso_val < today_iso:
                continue
            deadlines.append(
                UpcomingDeadlineItem(
                    announcement_id=ann.id,
                    announcement_title=ann.title,
                    category=ann.category,
                    priority=ann.priority,
                    label=item.get("label", "Important Date"),
                    date_text=item.get("date_text", ""),
                    iso_date=iso_val,
                    date_type=date_type,
                )
            )

    deadlines.sort(key=lambda d: (d.iso_date is None, d.iso_date or "9999-12-31"))
    return deadlines[:limit]
