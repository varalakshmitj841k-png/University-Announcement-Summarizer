# Project NOIR (M50) — PDF Extraction & Grounded AI Summarization Engine

**REVA University • School of CSE (AIML) • 3rd Semester (CSE-AIML-D)**  
**Project:** University Announcement Summarizer (AI for Smart Campus — Module M50)  
**Team:** NOIR  

---

## Student Details
- **Name:** Varalakshmi T J
- **SRN:** `R25EA239`
- **Assigned Responsibility:** PDF Extraction & Grounded AI Summarization Engine

## Module Overview
Implemented automated PDF text extraction using PyMuPDF with scanned-PDF and SHA-256 duplicate rejection, the dual-LLM summarization pipeline (Google Gemini primary + OpenAI fallback), structured deadline/checklist extraction, and the circular upload interface.

## Files Included in This Repository
- `backend/app/services/pdf_service.py`
- `backend/app/services/ai_service.py`
- `backend/app/services/announcement_service.py`
- `backend/app/models/announcement.py`
- `backend/app/schemas/announcement.py`
- `backend/app/api/v1/announcements.py`
- `frontend/src/app/upload/page.tsx`

## Project Links
- **Live Deployed Application:** https://university-announcements-blond.vercel.app
- **Main Team Repository:** https://github.com/Shivabhalke1/University-announcements

## How to Push This Folder to Your GitHub
```bash
git init
git add .
git commit -m "PDF Extraction & Grounded AI Summarization Engine - Varalakshmi T J (R25EA239)"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```
