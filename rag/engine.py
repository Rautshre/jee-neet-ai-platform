"""
RAG Engine
----------
• Ingests PDFs (books, test papers, PYQs) into a persistent ChromaDB vector store
• Retrieves top-K relevant chunks for any query
• Tracks which chunks came from uploaded material vs built-in knowledge
"""

import json, hashlib
from pathlib import Path
from typing import List, Optional
 
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from config.settings import (
    EMBED_MODEL, VEC_DIR, EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_DOCS
)

class RAGEngine:
    """Wraps Langchain's document pipeline:
        load->split->embed->store->retrieve
    """
    REGISTRY_FILE = VEC_DIR / "ingested_files.json"
    COLLECTION_NAME = "jee_neet_kb"
    
    def __init__(self):
        print(f"  [RAG] Loading embedding model: {EMBED_MODEL} …")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        print("  [RAG] Embeddings ready.")
 
        self.vectorstore = Chroma(
            collection_name=self.COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=str(VEC_DIR),
        )
        self._registry = self._load_registry()
        count = self.vectorstore._collection.count()
        print(f"  [RAG] Vector store ready ({count} chunks).")
        
    # ── Registry ──────────────────────────────────────────────────────────────
    def _load_registry(self) -> dict:
        if self.REGISTRY_FILE.exists():
            return json.loads(self.REGISTRY_FILE.read_text())
        return {}
 
    def _save_registry(self):
        self.REGISTRY_FILE.write_text(json.dumps(self._registry, indent=2))
 
    def _file_hash(self, path: str) -> str:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                h.update(block)
        return h.hexdigest()    
    
    # ── Ingest ────────────────────────────────────────────────────────────────
    def ingest_pdf(self, pdf_path: str, doc_type: str = "book",
                   subject: str = "", tags: List[str] = None) -> dict:
        """
        Full LangChain pipeline:
          PyPDFLoader → RecursiveCharacterTextSplitter → Chroma.add_documents
        """
        path = Path(pdf_path)
        if not path.exists():
            return {"status": "error", "message": f"File not found: {pdf_path}"}
 
        file_hash = self._file_hash(pdf_path)
        if file_hash in self._registry:
            return {"status": "skipped",
                    "message": f"Already ingested: {path.name}",
                    "chunks": self._registry[file_hash]["chunks"]}
 
        # 1. Load with LangChain PyPDFLoader
        print(f"  [RAG] Loading PDF: {path.name} …")
        loader = PyPDFLoader(str(path))
        raw_docs: List[Document] = loader.load()
 
        if not raw_docs:
            return {"status": "error", "message": "No pages extracted."}
 
        # 2. Split with LangChain RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks: List[Document] = splitter.split_documents(raw_docs)
 
        # 3. Enrich metadata
        for chunk in chunks:
            chunk.metadata.update({
                "source":   path.name,
                "doc_type": doc_type,
                "subject":  subject,
                "tags":     ",".join(tags or []),
                "file_hash": file_hash,
            })
 
        print(f"  [RAG] Embedding {len(chunks)} chunks into Chroma …")
        # 4. Store in Chroma (LangChain handles embedding internally)
        self.vectorstore.add_documents(chunks)
 
        self._registry[file_hash] = {
            "file": path.name, "doc_type": doc_type,
            "subject": subject, "chunks": len(chunks),
        }
        self._save_registry()
        return {"status": "success", "file": path.name, "chunks": len(chunks)}
 
    # ── Retriever ─────────────────────────────────────────────────────────────
    def get_retriever(self, top_k: int = TOP_K_DOCS,
                      subject_filter: Optional[str] = None):
        """
        Return a LangChain VectorStoreRetriever.
        Agents use this directly in LCEL chains.
        """
        search_kwargs: dict = {"k": top_k}
        if subject_filter:
            search_kwargs["filter"] = {"subject": subject_filter}
 
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs=search_kwargs,
        )
 
    def retrieve(self, query: str, top_k: int = TOP_K_DOCS,
                 subject_filter: Optional[str] = None) -> List[Document]:
        """Direct retrieval — returns LangChain Document objects."""
        retriever = self.get_retriever(top_k, subject_filter)
        return retriever.invoke(query)
 
    # ── Helpers ───────────────────────────────────────────────────────────────
    def get_stats(self) -> dict:
        count = self.vectorstore._collection.count()
        return {
            "total_chunks":   count,
            "ingested_files": len(self._registry),
            "files":          [v["file"] for v in self._registry.values()],
        }
 
    def list_ingested(self) -> List[dict]:
        return list(self._registry.values())