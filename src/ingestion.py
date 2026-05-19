"""
Document Ingestion & Chunking Module
======================================
Handles: PDF loading, chunking strategies, embedding generation, ChromaDB storage
"""

from pathlib import Path
from typing import List, Optional, Literal
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
)
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document


ChunkStrategy = Literal["recursive", "character", "token"]


class ChunkingModule:
    """Implements multiple chunking strategies for different document types."""

    @staticmethod
    def get_splitter(
        strategy: ChunkStrategy = "recursive",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        if strategy == "recursive":
            return RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""],
                length_function=len,
            )
        elif strategy == "character":
            return CharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separator="\n",
            )
        elif strategy == "token":
            return TokenTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    @staticmethod
    def split(
        docs: List[Document],
        strategy: ChunkStrategy = "recursive",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> List[Document]:
        splitter = ChunkingModule.get_splitter(strategy, chunk_size, chunk_overlap)
        return splitter.split_documents(docs)


class EmbeddingModule:
    """Manages embedding model selection and generation."""

    AVAILABLE_MODELS = {
        "minilm": "all-MiniLM-L6-v2",        # Fast, lightweight
        "mpnet": "all-mpnet-base-v2",          # Better quality, slower
        "multilingual": "paraphrase-multilingual-MiniLM-L12-v2",  # Multilingual
    }

    def __init__(self, model_key: str = "minilm"):
        model_name = self.AVAILABLE_MODELS.get(model_key, model_key)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.model_name = model_name

    def get(self):
        return self.embeddings


class VectorStoreModule:
    """Wraps ChromaDB operations."""

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "support_kb",
        embedding_module: Optional[EmbeddingModule] = None,
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.emb = embedding_module or EmbeddingModule()
        self._store: Optional[Chroma] = None

    def build_from_docs(self, docs: List[Document]) -> "VectorStoreModule":
        """Create a new ChromaDB collection from documents."""
        self._store = Chroma.from_documents(
            documents=docs,
            embedding=self.emb.get(),
            persist_directory=self.persist_dir,
            collection_name=self.collection_name,
        )
        return self

    def load(self) -> "VectorStoreModule":
        """Load existing ChromaDB collection from disk."""
        self._store = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.emb.get(),
            collection_name=self.collection_name,
        )
        return self

    def search(self, query: str, k: int = 4) -> List[tuple]:
        """Similarity search with relevance scores."""
        assert self._store, "Store not initialized."
        return self._store.similarity_search_with_score(query, k=k)

    def count(self) -> int:
        """Number of stored vectors."""
        if not self._store:
            return 0
        return self._store._collection.count()


class IngestionPipeline:
    """
    Full pipeline: File → Chunks → Embeddings → ChromaDB
    Supports both PDF and plain text files.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        chunk_strategy: ChunkStrategy = "recursive",
        embedding_model: str = "minilm",
        persist_dir: str = "./chroma_db",
        collection_name: str = "support_kb",
    ):
        self.chunking = ChunkingModule()
        self.embedding = EmbeddingModule(model_key=embedding_model)
        self.vector_store = VectorStoreModule(
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_module=self.embedding,
        )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunk_strategy = chunk_strategy

    def load_file(self, file_path: str) -> List[Document]:
        """Auto-detect file type and load."""
        path = Path(file_path)
        if path.suffix.lower() == ".pdf":
            return PyPDFLoader(str(path)).load()
        elif path.suffix.lower() in [".txt", ".md"]:
            return TextLoader(str(path)).load()
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")

    def run(self, file_path: str) -> "IngestionPipeline":
        """Execute the full ingestion pipeline."""
        print(f"[PIPELINE] Starting ingestion for: {file_path}")
        docs = self.load_file(file_path)
        print(f"[PIPELINE] Loaded {len(docs)} document(s)")
        chunks = self.chunking.split(docs, self.chunk_strategy, self.chunk_size, self.chunk_overlap)
        print(f"[PIPELINE] Created {len(chunks)} chunks")
        self.vector_store.build_from_docs(chunks)
        print(f"[PIPELINE] Stored {self.vector_store.count()} vectors in ChromaDB")
        return self

    def retrieve(self, query: str, k: int = 4) -> List[tuple]:
        return self.vector_store.search(query, k=k)
