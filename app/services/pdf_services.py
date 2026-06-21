import os
import re
import unicodedata

from fastapi import UploadFile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.schema import Document

from app.services.vector_services import add_to_chroma
from app.services.advanced_translation_service import translate_to_english

PDF_DIR = "/data/pdfs"


def clean_text(text: str) -> str:
    """
    Basic text cleanup.
    """
    
    text = unicodedata.normalize("NFC", text)

    # Remove invisible characters
    text = re.sub(r'[\u200B-\u200D\uFEFF]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def try_ocr_extraction(file_path: str) -> list[Document]:
    """
    OCR fallback for scanned PDFs.
    """
    
    try:
        from pdf2image import convert_from_path
        import pytesseract

        documents = []

        images = convert_from_path(file_path)

        for page_num, image in enumerate(images):

            text = pytesseract.image_to_string(
                image,
                lang='sin+eng'
            )

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file_path,
                            "page": page_num
                        }
                    )
                )

        return documents

    except Exception as e:
        print(f"OCR failed: {str(e)}")
        return []


async def process_pdf(file: UploadFile):

    os.makedirs(PDF_DIR, exist_ok=True)

    file_path = os.path.join(PDF_DIR, file.filename)

    # Save uploaded file
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:

        # Extract text
        loader = PyPDFLoader(file_path)

        documents = loader.load()

        total_text = sum(
            len(doc.page_content)
            for doc in documents
        )

        # OCR fallback
        if not documents or total_text < 50:

            print("Trying OCR...")

            documents = try_ocr_extraction(file_path)

        if not documents:

            return {
                "status": "error",
                "message": "No text extracted from PDF"
            }

        # Translate all text to English
        translated_documents = []

        for doc in documents:

            cleaned_text = clean_text(doc.page_content)

            if len(cleaned_text) < 10:
                continue

            english_text = translate_to_english(cleaned_text)
            print(english_text)

            translated_documents.append(
                Document(
                    page_content=english_text,
                    metadata=doc.metadata
                )
            )
        

        # Chunking
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=150,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "? ",
                "! ",
                ", ",
                " "
            ]
        )

        chunks = text_splitter.split_documents(
            translated_documents
        )

        # Store embeddings
        add_to_chroma(chunks)

        return {
            "status": "success",
            "filename": file.filename,
            "num_chunks": len(chunks)
        }

    except Exception as e:

        import traceback

        return {
            "status": "error",
            "message": str(e),
            "traceback": traceback.format_exc()
        }