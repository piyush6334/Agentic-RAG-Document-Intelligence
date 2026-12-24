"""Turn files into sections of text, keeping page numbers and headings for citations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

SUPPORTED = {".pdf", ".docx", ".md", ".markdown", ".txt", ".rst"}

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass
class Section:
    text: str
    page: Optional[int] = None  # 1-based PDF page; None for formats without pages
    heading: Optional[str] = None


def parse_file(path: Path) -> List[Section]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(path)
    if suffix == ".docx":
        return _parse_docx(path)
    if suffix in {".md", ".markdown"}:
        return _parse_markdown(path.read_text(encoding="utf-8", errors="replace"))
    if suffix in {".txt", ".rst"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        return [Section(text)] if text.strip() else []
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _parse_pdf(path: Path) -> List[Section]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    sections = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            sections.append(Section(text, page=number))
    return sections


def _parse_docx(path: Path) -> List[Section]:
    import docx

    document = docx.Document(str(path))
    sections: List[Section] = []
    heading: Optional[str] = None
    buffer: List[str] = []

    def flush() -> None:
        if buffer:
            sections.append(Section("\n".join(buffer), heading=heading))
            buffer.clear()

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "") if paragraph.style is not None else ""
        if style.lower().startswith("heading") or style.lower() == "title":
            flush()
            heading = text
        else:
            buffer.append(text)
    flush()

    for table in document.tables:
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        rows = [row for row in rows if row.strip(" |")]
        if rows:
            sections.append(Section("\n".join(rows), heading="Table"))
    return sections


def _parse_markdown(text: str) -> List[Section]:
    sections: List[Section] = []
    heading: Optional[str] = None
    buffer: List[str] = []
    in_code = False

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(Section(body, heading=heading))
        buffer.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _MD_HEADING.match(line)
        if match:
            flush()
            heading = match.group(2)
        else:
            buffer.append(line)
    flush()
    return sections
