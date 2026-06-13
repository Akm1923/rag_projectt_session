"""Embeddings and FAISS vector store.

Builds a local FAISS index over document chunks using the BAAI/bge-m3
embedding model from HuggingFace. Runs entirely on CPU.
"""

from __future__ import annotations

import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import HF_TOKEN


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Instantiate the HuggingFace BGE-M3 embedding model."""
    # bge-m3 pulls from HuggingFace; make the token visible to the SDK.
    os.environ.setdefault("HF_TOKEN", HF_TOKEN or "")

    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def create_vector_store(chunks: list[Document]) -> FAISS:
    """Embed `chunks` and return a FAISS vector store ready for retrieval."""
    embeddings = get_embedding_model()
    return FAISS.from_documents(documents=chunks, embedding=embeddings)
