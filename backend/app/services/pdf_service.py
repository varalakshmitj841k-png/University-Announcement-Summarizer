import re
import unicodedata
from dataclasses import dataclass
import fitz  # PyMuPDF
from fastapi import HTTPException, status
from app.core.config import get_settings


@dataclass
class ExtractedPDFResult:
    text: str
    page_count: int
    char_count: int


def normalize_announcement_text(raw_text: str) -> str:
    """Clean and normalize extracted or pasted announcement text."""
    text = unicodedata.normalize("NFKC", raw_text)
    # Remove null bytes and non-printable control chars except newline/tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Normalize Windows/Mac line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse spaces/tabs within lines
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse 3+ consecutive newlines into 2
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return cleaned


def validate_announcement_text(text: str) -> str:
    """Normalize and validate text length for announcement processing."""
    cleaned = normalize_announcement_text(text)
    if len(cleaned) < 20:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Announcement text is too short (minimum 20 characters required).",
        )
    if len(cleaned) > 100_000:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Announcement text exceeds maximum allowed length of 100,000 characters.",
        )
    return cleaned


def extract_text_from_pdf(
    file_bytes: bytes,
    filename: str | None,
    content_type: str | None,
) -> ExtractedPDFResult:
    """Validate an uploaded PDF and extract normalized text using PyMuPDF."""
    settings = get_settings()

    if not filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Only PDF documents (.pdf) are supported.",
        )

    if content_type and content_type not in (
        "application/pdf",
        "application/x-pdf",
        "application/octet-stream",
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported content type '{content_type}'. Please upload a valid PDF.",
        )

    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded PDF file is empty.",
        )

    if len(file_bytes) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file does not appear to be a valid PDF document.",
        )

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not open PDF document. The file may be corrupted or encrypted.",
        ) from exc

    try:
        if doc.needs_pass:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Password-protected PDFs are not supported. Please unlock the PDF first.",
            )
        page_count = doc.page_count
        pages_text = [page.get_text("text") for page in doc]
    finally:
        doc.close()

    cleaned = normalize_announcement_text("\n\n".join(pages_text))
    if len(cleaned) < 20:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "No extractable text was found in this PDF. It appears to be a scanned or "
                "image-only PDF, and OCR is not supported. Please upload a text-based PDF or "
                "paste the announcement text manually."
            ),
        )

    if len(cleaned) > 100_000:
        cleaned = cleaned[:100_000]

    return ExtractedPDFResult(
        text=cleaned,
        page_count=page_count,
        char_count=len(cleaned),
    )
