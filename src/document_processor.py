"""
Handles turning raw PDFs into clean, chunked LangChain Documents.

The main gotcha with academic PDFs is that text extraction is messy -
headers/footers, weird line breaks from two-column layouts, references
sections that add noise, etc. We don't try to fully solve that here, just
clean up the obvious stuff before chunking.
"""

import os
import re
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

import config


def clean_text(text: str) -> str:
    """Strip out the extraction artifacts that show up most often in
    research paper PDFs - repeated whitespace, hyphenated line breaks, etc."""
    # join words that got split across a line break with a hyphen
    text = re.sub(r"-\n", "", text)
    # collapse multiple newlines/spaces
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def load_pdf(file_path: str, source_name: str = None):
    """Load a single PDF and return a list of page-level Documents with
    cleaned text and useful metadata attached (source, page number)."""
    loader = PyPDFLoader(file_path)
    pages = loader.load()

    source_name = source_name or os.path.basename(file_path)

    for i, page in enumerate(pages):
        page.page_content = clean_text(page.page_content)
        page.metadata["source"] = source_name
        page.metadata["page"] = i + 1

    return pages


def chunk_documents(documents, chunk_size=None, chunk_overlap=None):
    """Split page-level documents into smaller retrieval-friendly chunks.

    Using RecursiveCharacterTextSplitter because it tries to break on
    paragraph/sentence boundaries first, which keeps chunks semantically
    coherent instead of cutting mid-sentence.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or config.CHUNK_SIZE,
        chunk_overlap=chunk_overlap or config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    # give each chunk a stable id -- handy later for citation display
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx

    return chunks


def process_uploaded_files(file_paths: list):
    """Full pipeline: multiple PDFs in -> one flat list of chunks out,
    each chunk tagged with which paper it came from.

    This is the function app.py calls after a user uploads papers.
    """
    all_chunks = []
    paper_names = []

    for path in file_paths:
        name = os.path.basename(path)
        paper_names.append(name)

        pages = load_pdf(path, source_name=name)
        chunks = chunk_documents(pages)
        all_chunks.extend(chunks)

    return all_chunks, paper_names
