from io import BytesIO
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from rag.schemas import DocumentUnit

########## LECTURE DES DOCUMENTS ##########

# Une unite par page pour retrouver la page d'origine dans les citations.
def load_pdf(file) -> list[DocumentUnit]:
    reader = PdfReader(BytesIO(file.read()))
    pages = []

    for i, page in enumerate(reader.pages, start=1):
        # Extraction du texte present dans le PDF ; pas de reconnaissance OCR ici.
        text = page.extract_text() or ""
        if text.strip():
            pages.append(DocumentUnit(text=text, source=file.name, page=i, doc_type="pdf"))
    return pages


# Le texte des tableaux est ajoute apres les paragraphes du document Word.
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

    # Pas de numero de page : la pagination Word n'est pas extraite par ce lecteur.
    return [DocumentUnit(text=text, source=file.name, page=None, doc_type="docx")]


# Les octets non decodables en UTF-8 sont ignores pendant la lecture.
def load_txt(file) -> list[DocumentUnit]:
    text = file.read().decode("utf-8", errors="ignore")
    if not text.strip():
        return []

    return [DocumentUnit(text=text, source=file.name, page=None, doc_type="txt")]


########## CHOIX DU LECTEUR ##########

# On accepte le type MIME ou l'extension pour reconnaitre le format du fichier.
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
