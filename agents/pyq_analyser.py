"""
PYQ Analyser Agent — LangChain LCEL chain
------------------------------------------
Analyses Previous Year Question papers from the vector store.
Chain: retriever → ChatPromptTemplate → LLM → StrOutputParser
"""

from langchain_core.prompts        import ChatPromptTemplate
from langchain_core.output_parsers  import StrOutputParser
from langchain_core.runnables      import RunnablePassthrough, RunnableLambda
from langchain_core.documents      import Document
from typing import List

from rag.engine       import RAGEngine
from utils.llm_client import get_llm
from utils.console_ui import (console, print_section, print_ai_response,
                               print_info, print_warning, get_text, build_table)
from config.settings  import HIGH_WEIGHTAGE, EXAM_SUBJECTS, TOP_K_DOCS


def _fmt(docs: List[Document]) -> str:
    return "\n---\n".join(d.page_content for d in docs[:4]) if docs else ""


PYQ_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert {exam} exam strategist. "
     "Analyse the PYQ excerpts below and provide:\n"
     "1. Top 5 most-tested topics with frequency insight\n"
     "2. Emerging / new topics in recent years\n"
     "3. Topics most likely to appear next\n"
     "4. Quick revision priority list\n\n"
     "PYQ Material:\n{context}"),
    ("human", "Analyse PYQ trends for {exam}{subject_note}."),
])

PYQ_NO_CONTEXT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert {exam} exam strategist. "
     "⚠ No PYQ PDFs uploaded — answering from general knowledge. "
     "State this clearly.\n"
     "Provide:\n"
     "1. Top 5 historically tested topics\n"
     "2. Recent trend shifts (last 3 years)\n"
     "3. Predicted high-weightage topics\n"
     "4. Quick priority revision list"),
    ("human", "Analyse PYQ trends for {exam}{subject_note}."),
])


class PYQAnalyserAgent:
    name = "PYQ Analyser"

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

    def _show_baseline(self):
        rows = [
            (subj, topic, "⭐ High")
            for subj, topics in HIGH_WEIGHTAGE.get(self.exam, {}).items()
            for topic in topics
        ]
        console.print(build_table(
            f"{self.exam} Baseline High-Weightage Topics",
            ["Subject", "Topic", "Priority"], rows,
        ))

    def display_topic_hits(self, subject: str = ""):
        """Show how many PYQ chunks were found per topic."""
        print_section("📊 Topic Frequency from Uploaded PYQs")
        topics = [
            (subj, t)
            for subj, t_list in EXAM_SUBJECTS.get(self.exam, {}).items()
            if not subject or subj.lower() == subject.lower()
            for t in t_list
        ]
        rows, any_hit = [], False
        for subj, topic in topics:
            docs = self.rag.retrieve(
                f"{topic} {subj} question",
                top_k=3,
                subject_filter=subj or None,
            )
            pyq_docs = [d for d in docs if d.metadata.get("doc_type") == "pyq"]
            hw       = HIGH_WEIGHTAGE.get(self.exam, {}).get(subj, [])
            marker   = "⭐" if topic in hw else ""
            rows.append((subj, topic, str(len(pyq_docs)), marker))
            if pyq_docs:
                any_hit = True

        if not any_hit:
            print_warning("No PYQ PDFs ingested yet. Showing baseline weightage.")
            self._show_baseline()
            return

        rows.sort(key=lambda r: -int(r[2]))
        console.print(build_table(
            f"{self.exam} PYQ Topic Frequency",
            ["Subject", "Topic", "PYQ Hits", "High Weightage"], rows,
        ))

    def ai_trend_summary(self, subject: str = "") -> str:
        docs = self.rag.retrieve(
            f"previous year questions trend {subject} {self.exam}",
            top_k=TOP_K_DOCS,
        )
        pyq_docs = [d for d in docs if d.metadata.get("doc_type") == "pyq"]
        subject_note = f" — {subject}" if subject else ""

        if pyq_docs:
            print_info(f"Analysing {len(pyq_docs)} PYQ chunk(s) with LangChain chain…")
            chain = (
                RunnablePassthrough()
                | RunnableLambda(lambda x: {
                    "exam":         x["exam"],
                    "subject_note": x["subject_note"],
                    "context":      _fmt(x["docs"]),
                  })
                | PYQ_ANALYSIS_PROMPT
                | self.llm
                | self.parser
            )
            response = chain.invoke({
                "exam": self.exam, "subject_note": subject_note, "docs": pyq_docs,
            })
        else:
            print_warning("No PYQ material found — using model knowledge.")
            chain = (
                RunnablePassthrough()
                | RunnableLambda(lambda x: {
                    "exam":         x["exam"],
                    "subject_note": x["subject_note"],
                  })
                | PYQ_NO_CONTEXT_PROMPT
                | self.llm
                | self.parser
            )
            response = chain.invoke({"exam": self.exam, "subject_note": subject_note})

        sources = [{"source": d.metadata.get("source","?"), "score":"—"} for d in pyq_docs]
        print_ai_response(response, sources or None)
        return response

    def interactive(self):
        print_section("📊 PYQ Trend Analyser")
        subject = get_text("Subject to analyse (or blank for all)")
        self.display_topic_hits(subject)
        self.ai_trend_summary(subject)