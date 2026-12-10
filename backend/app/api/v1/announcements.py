from datetime import date
from uuid import UUID
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from sqlalchemy.orm import Session
from app.api.v1.admin import ADMIN_ROLES
from app.api.v1.communities import require_community_membership
from app.core.database import get_db
from app.core.security import (
    enforce_ai_rate_limit,
    get_current_user,
    get_optional_current_user,
    sanitize_filename,
)
from app.models.community import User
from app.schemas.announcement import (
    AnnouncementAdminUpdate,
    AnnouncementCreateText,
    AnnouncementListResponse,
    AnnouncementQuestionRequest,
    AnnouncementQuestionResponse,
    AnnouncementResponse,
    PDFPreviewResponse,
)
from app.services import announcement_service
from app.services.ai_service import AIServiceError, ask_question_about_announcement
from app.services.pdf_service import extract_text_from_pdf, validate_announcement_text

router = APIRouter(prefix="/api/v1/announcements", tags=["Announcements"])


def _enforce_notice_admin_scope(
    current_user: User,
    *,
    notice_scope: str,
    target_department: str | None,
) -> tuple[str, str | None]:
    if current_user.role not in ADMIN_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator access required to publish announcements.",
        )
    if current_user.role == "dept_admin":
        if not current_user.department:
            raise HTTPException(status_code=403, detail="Department Admin has no assigned department.")
        resolved_scope = (
            notice_scope if notice_scope in ("department", "class_section") else "department"
        )
        return resolved_scope, current_user.department
    if current_user.role == "general_admin":
        resolved_scope = (
            notice_scope if notice_scope in ("university", "placements") else "university"
        )
        return resolved_scope, None
    return notice_scope, target_department


@router.post("/preview-pdf", response_model=PDFPreviewResponse)
async def preview_pdf_text(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
) -> PDFPreviewResponse:
    """Extract and preview normalized text from an uploaded PDF without saving or calling AI."""
    if current_user.role not in ADMIN_ROLES and current_user.role != "community_admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    file_bytes = await file.read()
    extracted = extract_text_from_pdf(file_bytes, file.filename, file.content_type)
    return PDFPreviewResponse(
        filename=sanitize_filename(file.filename),
        char_count=extracted.char_count,
        page_count=extracted.page_count,
        extracted_text=extracted.text,
    )


@router.post(
    "/upload",
    response_model=AnnouncementResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_announcement_pdf(
    request: Request,
    file: UploadFile = File(...),
    auto_summarize: bool = Form(default=True),
    is_published: bool = Form(default=True),
    notice_scope: str = Form(default="university"),
    target_department: str | None = Form(default=None),
    community_id: UUID | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnnouncementResponse:
    """Upload a PDF announcement, extract text, persist it, and optionally run AI summarization."""
    if community_id is not None:
        require_community_membership(db, community_id, current_user, require_admin=True)
        resolved_scope, resolved_dept = "university", None
    else:
        resolved_scope, resolved_dept = _enforce_notice_admin_scope(
            current_user, notice_scope=notice_scope, target_department=target_department
        )

    if auto_summarize:
        enforce_ai_rate_limit(request)

    file_bytes = await file.read()
    extracted = extract_text_from_pdf(file_bytes, file.filename, file.content_type)
    safe_name = sanitize_filename(file.filename)

    record = announcement_service.create_announcement_record(
        db,
        original_text=extracted.text,
        source_type="pdf",
        original_filename=safe_name,
        is_published=is_published,
        notice_scope=resolved_scope,
        target_department=resolved_dept,
        community_id=community_id,
    )

    if auto_summarize:
        record = announcement_service.run_ai_summarization(db, record)

    return AnnouncementResponse.model_validate(record)


@router.post(
    "/text",
    response_model=AnnouncementResponse,
    status_code=status.HTTP_201_CREATED,
)
def submit_announcement_text(
    request: Request,
    payload: AnnouncementCreateText,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnnouncementResponse:
    """Submit announcement text manually, persist it, and optionally run AI summarization."""
    if payload.community_id is not None:
        require_community_membership(db, payload.community_id, current_user, require_admin=True)
        resolved_scope, resolved_dept = "university", None
    else:
        resolved_scope, resolved_dept = _enforce_notice_admin_scope(
            current_user,
            notice_scope=payload.notice_scope,
            target_department=payload.target_department,
        )

    if payload.auto_summarize:
        enforce_ai_rate_limit(request)

    cleaned_text = validate_announcement_text(payload.text)
    record = announcement_service.create_announcement_record(
        db,
        original_text=cleaned_text,
        source_type="text",
        title=payload.title,
        is_published=payload.is_published,
        notice_scope=resolved_scope,
        target_department=resolved_dept,
        community_id=payload.community_id,
    )

    if payload.auto_summarize:
        record = announcement_service.run_ai_summarization(db, record)

    return AnnouncementResponse.model_validate(record)


@router.get("/search", response_model=AnnouncementListResponse)
def search_announcements(
    q: str = Query(..., min_length=1, max_length=200),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    category: str | None = Query(default=None),
    priority: str | None = Query(default=None),
    date_from: date | None = Query(default=None),
    date_to: date | None = Query(default=None),
    include_drafts: bool = Query(default=False),
    community_id: UUID | None = Query(default=None),
    scope: str | None = Query(default=None),
    current_user: User | None = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
) -> AnnouncementListResponse:
    """Search announcements by keyword across title, original text, and AI summaries."""
    if community_id is not None:
        if current_user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        require_community_membership(db, community_id, current_user)
    return announcement_service.list_announcements(
        db,
        page=page,
        page_size=page_size,
        category=category,
        priority=priority,
        date_from=date_from,
        date_to=date_to,
        q=q,
        include_drafts=include_drafts,
        community_id=community_id,
        scope=scope,
        current_user=current_user,
    )


@router.get("", response_model=AnnouncementListResponse)
def list_announcements(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    category: str | None = Query(default=None),
    priority: str | None = Query(default=None),
    date_from: date | None = Query(default=None),
    date_to: date | None = Query(default=None),
    include_drafts: bool = Query(default=False),
    community_id: UUID | None = Query(default=None),
    scope: str | None = Query(default=None),
    current_user: User | None = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
) -> AnnouncementListResponse:
    """List announcements with optional category, priority, and date filters."""
    if community_id is not None:
        if current_user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        require_community_membership(db, community_id, current_user)
    return announcement_service.list_announcements(
        db,
        page=page,
        page_size=page_size,
        category=category,
        priority=priority,
        date_from=date_from,
        date_to=date_to,
        include_drafts=include_drafts,
        community_id=community_id,
        scope=scope,
        current_user=current_user,
    )


@router.get("/{announcement_id}", response_model=AnnouncementResponse)
def get_announcement(
    announcement_id: UUID,
    current_user: User | None = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
) -> AnnouncementResponse:
    """Retrieve a single announcement and its AI summary by ID."""
    record = announcement_service.get_announcement_by_id(db, announcement_id)
    if record.community_id is not None:
        if current_user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        require_community_membership(db, record.community_id, current_user)
    return AnnouncementResponse.model_validate(record)


@router.post("/{announcement_id}/summarize", response_model=AnnouncementResponse)
def summarize_announcement(
    request: Request,
    announcement_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnnouncementResponse:
    """Trigger or retry AI summarization for an existing announcement."""
    if current_user.role not in ADMIN_ROLES:
        raise HTTPException(status_code=403, detail="Administrator access required.")
    enforce_ai_rate_limit(request)
    record = announcement_service.get_announcement_by_id(db, announcement_id)
    if (
        current_user.role == "dept_admin"
        and record.target_department != current_user.department
    ):
        raise HTTPException(status_code=403, detail="Cannot modify another department's notice.")
    updated = announcement_service.run_ai_summarization(db, record)
    return AnnouncementResponse.model_validate(updated)


@router.patch("/{announcement_id}", response_model=AnnouncementResponse)
def update_announcement_admin(
    announcement_id: UUID,
    payload: AnnouncementAdminUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnnouncementResponse:
    """Allow an authorized administrator to correct category, priority, or publish status."""
    if current_user.role not in ADMIN_ROLES:
        raise HTTPException(status_code=403, detail="Administrator access required.")
    record = announcement_service.get_announcement_by_id(db, announcement_id)
    if (
        current_user.role == "dept_admin"
        and record.target_department != current_user.department
    ):
        raise HTTPException(status_code=403, detail="Cannot modify another department's notice.")
    updated = announcement_service.update_announcement_admin(db, announcement_id, payload)
    return AnnouncementResponse.model_validate(updated)


@router.post("/{announcement_id}/ask", response_model=AnnouncementQuestionResponse)
def ask_announcement_question(
    request: Request,
    announcement_id: UUID,
    payload: AnnouncementQuestionRequest,
    current_user: User | None = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
) -> AnnouncementQuestionResponse:
    """Answer a student question strictly grounded in the announcement's original text."""
    enforce_ai_rate_limit(request)
    record = announcement_service.get_announcement_by_id(db, announcement_id)
    if record.community_id is not None:
        if current_user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        require_community_membership(db, record.community_id, current_user)
    try:
        answer, grounded, model_label = ask_question_about_announcement(
            record.original_text, payload.question
        )
    except AIServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    return AnnouncementQuestionResponse(answer=answer, grounded=grounded, ai_model=model_label)


@router.delete("/{announcement_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_announcement(
    announcement_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """Allow an authorized administrator to delete an announcement."""
    if current_user.role not in ADMIN_ROLES:
        raise HTTPException(status_code=403, detail="Administrator access required.")
    record = announcement_service.get_announcement_by_id(db, announcement_id)
    if (
        current_user.role == "dept_admin"
        and record.target_department != current_user.department
    ):
        raise HTTPException(status_code=403, detail="Cannot delete another department's notice.")
    announcement_service.delete_announcement(db, announcement_id)
