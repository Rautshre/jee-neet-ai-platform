"""
PDF Manager Agent
-----------------
Upload, list, and manage PDFs in the LangChain/Chroma knowledge base.
Uses RAGEngine which internally runs the full LangChain pipeline:
  PyPDFLoader → RecursiveCharacterTextSplitter → HuggingFaceEmbeddings → Chroma
"""

import shutil
from pathlib import Path

from rag.engine       import RAGEngine
from utils.console_ui import (console, print_section, print_success,
                               print_error, print_info, print_warning,
                               get_text, confirm, build_table)
from config.settings  import PDF_DIR, EXAM_SUBJECTS


class PDFManagerAgent:
    name = "PDF Manager"

    DOC_TYPES = {
        "1": ("book",        "Textbook / Reference Book"),
        "2": ("pyq",         "Previous Year Question Paper"),
        "3": ("test_paper",  "Test / Sample Paper"),
        "4": ("notes",       "Study Notes / Summary"),
    }

    def __init__(self, rag: RAGEngine):
        self.rag = rag

    def upload_pdf(self, src_path: str, doc_type: str = "book",
                   subject: str = "", tags: list = None):
        src = Path(src_path)
        if not src.exists():
            print_error(f"File not found: {src_path}")
            return

        dest = PDF_DIR / src.name
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
            print_info(f"Copied → {dest}")

        print_info(f"Running LangChain ingest pipeline for '{src.name}' …")
        result = self.rag.ingest_pdf(str(dest), doc_type, subject, tags or [])

        if result["status"] == "success":
            print_success(
                f"✓ Ingested: {result['file']}  "
                f"({result['chunks']} chunks added to Chroma)"
            )
        elif result["status"] == "skipped":
            print_warning(result["message"])
        else:
            print_error(result["message"])

    def list_files(self):
        files = self.rag.list_ingested()
        if not files:
            print_warning("No PDFs ingested yet.")
            return
        rows = [
            (f["file"], f["doc_type"], f["subject"], str(f["chunks"]))
            for f in files
        ]
        console.print(build_table(
            "📚 Knowledge Base — Ingested Files",
            ["File", "Type", "Subject", "Chunks"],
            rows,
        ))

    def show_stats(self):
        stats = self.rag.get_stats()
        console.print(build_table(
            "🗄 Knowledge Base Stats",
            ["Metric", "Value"],
            [
                ("Total Chunks in Chroma", stats["total_chunks"]),
                ("Total Files Ingested",   stats["ingested_files"]),
            ],
        ))

    def interactive(self):
        print_section("📂 PDF Manager")
        all_subjects = sorted({
            subj
            for subjects in EXAM_SUBJECTS.values()
            for subj in subjects
        })

        while True:
            console.print("\n[bold yellow]PDF Manager:[/bold yellow]")
            console.print("  [cyan]1.[/cyan] Upload a new PDF")
            console.print("  [cyan]2.[/cyan] List ingested files")
            console.print("  [cyan]3.[/cyan] Show KB stats")
            console.print("  [cyan]4.[/cyan] Back to main menu")
            choice = get_text("Choose").strip()

            if choice == "1":
                path = get_text("Full path to PDF file").strip()

                console.print("\nDocument type:")
                for k, (_, label) in self.DOC_TYPES.items():
                    console.print(f"  [cyan]{k}.[/cyan] {label}")
                dtype_key      = get_text("Type (1-4)").strip()
                dtype, _       = self.DOC_TYPES.get(dtype_key, ("book", "Book"))

                console.print(f"\nSubjects: {' / '.join(all_subjects)}")
                subject  = get_text("Subject (or blank)").strip()
                tags_raw = get_text("Tags — comma-separated (or blank)").strip()
                tags     = [t.strip() for t in tags_raw.split(",") if t.strip()]

                self.upload_pdf(path, dtype, subject, tags)

            elif choice == "2":
                self.list_files()

            elif choice == "3":
                self.show_stats()

            elif choice == "4":
                break