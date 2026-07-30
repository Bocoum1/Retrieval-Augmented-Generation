from io import BytesIO
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from rag.schemas import DocumentUnit


def load_pdf(file) -> list[DocumentUnit]:
    reader = PdfReader(BytesIO(file.read()))
    pages = []

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(DocumentUnit(text=text, source=file.name, page=i, doc_type="pdf"))
    return pages


def load_docx(file) -> list[DocumentUnit]:
    doc = Document(BytesIO(file.read()))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    table_rows = [
        " | ".join(cell.text.strip() for cell in row.cells)
        for table in doc.tables
        for row in table.rows
        if any(cell.text.strip() for cell in row.cells)
    ]
    text = "\n".join(paragraphs + table_rows)
    if not text.strip():
        return []

    return [DocumentUnit(text=text, source=file.name, page=None, doc_type="docx")]


def load_txt(file) -> list[DocumentUnit]:
    text = file.read().decode("utf-8", errors="ignore")
    if not text.strip():
        return []

    return [DocumentUnit(text=text, source=file.name, page=None, doc_type="txt")]


def load_document(file) -> list[DocumentUnit]:
    extension = Path(file.name).suffix.casefold()

    if file.type == "application/pdf" or extension == ".pdf":
        return load_pdf(file)

    if (
        file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        or extension == ".docx"
    ):
        return load_docx(file)

    if file.type == "text/plain" or extension == ".txt":
        return load_txt(file)

    return []
