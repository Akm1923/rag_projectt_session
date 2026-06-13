"""PDF loading and text chunking.

Wraps PyPDFLoader and RecursiveCharacterTextSplitter so the rest of the
app receives a clean list[Document] of chunks ready for embedding.
"""

from __future__ import annotations

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def load_pdf(file_path: str) -> list[Document]:
    """Load a PDF from disk and return one Document per page."""
    loader = PyPDFLoader(file_path)
    return loader.load()


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split a list of Documents into smaller overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def load_and_split_pdf(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """One-shot helper: load a PDF and return its text chunks."""
    documents = load_pdf(file_path)
    return split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
