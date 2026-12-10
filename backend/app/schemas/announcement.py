from datetime import datetime
from typing import Literal
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, field_validator

ANNOUNCEMENT_CATEGORIES = (
    "Examination",
    "Events",
    "Holidays",
    "Placements",
    "Fees and Payments",
    "Registration",
    "Workshops",
    "Academic Notices",
    "General Announcements",
    "Other",
)

CategoryLiteral = Literal[
    "Examination",
    "Events",
    "Holidays",
    "Placements",
    "Fees and Payments",
    "Registration",
    "Workshops",
    "Academic Notices",
    "General Announcements",
    "Other",
]

PriorityLevel = Literal["HIGH", "MEDIUM", "LOW"]

NoticeScopeLiteral = Literal["university", "department", "class_section", "placements"]

DateTypeLiteral = Literal[
    "start_date",
    "end_date",
    "registration_deadline",
    "examination_date",
    "event_date",
    "circular_date",
    "other",
]


class ExtractedDateItem(BaseModel):
    """Structured date/deadline extracted verbatim from the source announcement."""

    label: str = Field(..., min_length=1, max_length=200)
    date_text: str = Field(..., min_length=1, max_length=200)
    iso_date: str | None = Field(
        default=None,
        description="Optional YYYY-MM-DD normalized date when unambiguous.",
    )
    date_type: DateTypeLiteral = "other"


class AIStructuredOutput(BaseModel):
    """Strict schema validated against LLM JSON responses."""

    title: str = Field(..., min_length=3, max_length=500)
    organization: str | None = Field(default=None, max_length=255)
    event_name: str | None = Field(default=None, max_length=255)
    target_audience: list[str] = Field(default_factory=list)
    short_summary: str = Field(..., min_length=10)
    detailed_summary: str = Field(..., min_length=20)
    main_purpose: str = Field(..., min_length=5)
    student_friendly_explanation: str | None = Field(default=None)
    category: CategoryLiteral
    priority: PriorityLevel
    priority_reason: str = Field(..., min_length=5)
    important_points: list[str] = Field(default_factory=list)
    important_dates: list[ExtractedDateItem] = Field(default_factory=list)
    venue: str | None = Field(default=None, max_length=500)
    timings: str | None = Field(default=None, max_length=255)
    instructions: list[str] = Field(default_factory=list)
    required_actions: list[str] = Field(default_factory=list)
    contact_information: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)

    @field_validator(
        "target_audience",
        "important_points",
        "instructions",
        "required_actions",
        "contact_information",
        "missing_information",
        mode="before",
    )
    @classmethod
    def coerce_none_list(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()]

    @field_validator("important_dates", mode="before")
    @classmethod
    def coerce_none_dates(cls, value: object) -> list:
        if value is None:
            return []
        return value


class AnnouncementCreateText(BaseModel):
    """Payload for manual announcement text submission."""

    title: str | None = Field(default=None, max_length=500)
    text: str = Field(..., min_length=20, max_length=100000)
    auto_summarize: bool = True
    is_published: bool = True
    notice_scope: NoticeScopeLiteral = "university"
    target_department: str | None = Field(default=None, max_length=150)
    community_id: UUID | None = None

    @field_validator("text")
    @classmethod
    def validate_non_whitespace_text(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 20:
            raise ValueError("Announcement text must contain at least 20 non-whitespace characters.")
        return cleaned


class AnnouncementAdminUpdate(BaseModel):
    """Payload for authorized admin category/priority/publish updates."""

    category: CategoryLiteral | None = None
    priority: PriorityLevel | None = None
    priority_reason: str | None = Field(default=None, min_length=5, max_length=1000)
    is_published: bool | None = None
    notice_scope: NoticeScopeLiteral | None = None


class AnnouncementQuestionRequest(BaseModel):
    """Student question about a specific announcement."""

    question: str = Field(..., min_length=3, max_length=500)


class AnnouncementQuestionResponse(BaseModel):
    answer: str
    grounded: bool
    ai_model: str


class AISummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    announcement_id: UUID
    organization: str | None = None
    event_name: str | None = None
    target_audience: list[str] = Field(default_factory=list)
    short_summary: str
    detailed_summary: str
    main_purpose: str
    student_friendly_explanation: str | None = None
    important_points: list[str]
    extracted_dates: list[ExtractedDateItem]
    venue: str | None = None
    timings: str | None = None
    instructions: list[str]
    required_actions: list[str]
    contact_information: list[str]
    missing_information: list[str]
    ai_model: str
    created_at: datetime


class AnnouncementResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    original_text: str
    original_filename: str | None = None
    file_url: str | None = None
    category: str
    priority: str
    priority_reason: str | None = None
    source_type: str
    processing_status: str
    is_published: bool = True
    notice_scope: str = "university"
    target_department: str | None = None
    community_id: UUID | None = None
    created_at: datetime
    updated_at: datetime
    ai_summary: AISummaryResponse | None = None


class AnnouncementListResponse(BaseModel):
    items: list[AnnouncementResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


class CategoryCount(BaseModel):
    category: str
    count: int


class PriorityCount(BaseModel):
    priority: str
    count: int


class DashboardStatisticsResponse(BaseModel):
    total_announcements: int
    high_priority_count: int
    medium_priority_count: int
    low_priority_count: int
    completed_count: int
    upcoming_deadlines_count: int
    categories: list[CategoryCount]
    priorities: list[PriorityCount]


class UpcomingDeadlineItem(BaseModel):
    announcement_id: UUID
    announcement_title: str
    category: str
    priority: str
    label: str
    date_text: str
    iso_date: str | None = None
    date_type: str


class PDFPreviewResponse(BaseModel):
    filename: str
    char_count: int
    page_count: int
    extracted_text: str
