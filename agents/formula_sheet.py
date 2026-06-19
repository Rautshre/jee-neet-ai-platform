"""
Formula Sheet Agent — LangChain LCEL chain
-------------------------------------------
Extracts / generates formula sheets using RAG + LLM.
Chain: retriever → format_docs → ChatPromptTemplate → LLM → StrOutputParser
"""

from langchain_core.prompts        import ChatPromptTemplate
from langchain_core.output_parsers  import StrOutputParser
from langchain_core.runnables      import RunnablePassthrough, RunnableLambda
from langchain_core.documents      import Document
from typing import List

from rag.engine       import RAGEngine
from utils.llm_client import get_llm
from utils.console_ui import (console, print_section, print_ai_response,
                               print_info, print_warning, get_text, confirm)
from config.settings  import TOP_K_DOCS


def _fmt(docs: List[Document]) -> str:
    return "\n---\n".join(
        f"[{d.metadata.get('source','?')}]\n{d.page_content}" for d in docs
    ) if docs else ""


RAG_FORMULA_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert {exam} tutor. "
     "Extract ALL formulas, equations, laws and key relations from the "
     "reference text below for the topic '{topic}'. "
     "Format as a clean formula sheet with:\n"
     "- Clear section headings\n"
     "- Each formula in standard notation\n"
     "- One-line meaning/note per formula\n"
     "- SI units where applicable\n\n"
     "### Reference Material:\n{context}"),
    ("human", "Generate a complete formula sheet for '{topic}' ({subject}) for {exam}."),
])

GEN_FORMULA_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert {exam} tutor. "
     "⚠ No uploaded material found — generating from general knowledge. "
     "Create a comprehensive formula sheet for '{topic}' relevant to {exam}. Include:\n"
     "- All important formulas with variable definitions\n"
     "- Key laws and their mathematical form\n"
     "- Common derived results\n"
     "- Quick tips / conditions of validity\n"
     "Format with clear section headings."),
    ("human", "Generate a complete formula sheet for '{topic}' ({subject}) for {exam}."),
])


class FormulaSheetAgent:
    name = "Formula Sheet"

    def __init__(self, rag: RAGEngine, exam: str = "JEE"):
        self.rag    = rag
        self.exam   = exam


    @property
    def llm(self):
        if not hasattr(self, "_llm_instance") or self._llm_instance is None:
            self._llm_instance = get_llm(temperature=0.3)
        return self._llm_instance

    @property
    def parser(self):
        if not hasattr(self, "_parser_instance") or self._parser_instance is None:
            from langchain_core.output_parsers import StrOutputParser
            self._parser_instance = StrOutputParser()
        return self._parser_instance

    def generate_sheet(self, topic: str, subject: str = "") -> str:
        print_info(f"Building formula sheet for: {topic}")

        docs = self.rag.retrieve(
            f"formulas equations laws {topic} {subject}",
            top_k=TOP_K_DOCS,
            subject_filter=subject or None,
        )

        if docs:
            print_info(f"Extracting formulas from {len(docs)} uploaded chunk(s).")
            chain = (
                RunnablePassthrough()
                | RunnableLambda(lambda x: {
                    "exam":    x["exam"],
                    "topic":   x["topic"],
                    "subject": x["subject"] or "General",
                    "context": _fmt(x["docs"]),
                  })
                | RAG_FORMULA_PROMPT
                | self.llm
                | self.parser
            )
            response = chain.invoke({
                "exam": self.exam, "topic": topic,
                "subject": subject, "docs": docs,
            })
            sources = [{"source": d.metadata.get("source","?"), "score":"—"} for d in docs]
        else:
            print_warning("No uploaded material — generating from model knowledge.")
            chain = (
                RunnablePassthrough()
                | RunnableLambda(lambda x: {
                    "exam":    x["exam"],
                    "topic":   x["topic"],
                    "subject": x["subject"] or "General",
                  })
                | GEN_FORMULA_PROMPT
                | self.llm
                | self.parser
            )
            response = chain.invoke({
                "exam": self.exam, "topic": topic, "subject": subject,
            })
            sources = None

        print_ai_response(response, sources)
        return response

    def interactive(self):
        print_section("📐 Formula Sheet Generator")
        console.print("[dim]Instant formula sheets for any topic. Type 'back' to exit.[/dim]\n")
        while True:
            subject = get_text("Subject (Physics/Chemistry/Math/Biology or blank)")
            topic   = get_text("Topic name (e.g. 'Electromagnetic Induction')")
            if topic.lower() in ("back", "exit"):
                break
            self.generate_sheet(topic, subject)
            if not confirm("Generate another formula sheet?"):
                break