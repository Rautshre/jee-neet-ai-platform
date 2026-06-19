"""
Topic Study Agent — LangChain LCEL chain
-----------------------------------------
Deep-dive explanation: concept → key points → formulas → example → mistakes → PYQ trend
Uses RAG retriever in an LCEL chain.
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


STUDY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert {exam} teacher explaining '{topic}' to a student.\n"
     "{material_note}\n\n"
     "Structure your response exactly as:\n"
     "## 1. Core Concept\n"
     "## 2. Key Points / Rules\n"
     "## 3. Important Formulas\n"
     "## 4. Solved Example\n"
     "## 5. Common Mistakes to Avoid\n"
     "## 6. PYQ Trend (1-2 lines)\n\n"
     "{context}"),
    ("human", "Explain '{topic}' ({subject}) in depth for {exam}."),
])

FOLLOWUP_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert {exam} tutor. We were discussing '{topic}'.\n{context}"),
    ("human", "{question}"),
])


class TopicStudyAgent:
    name = "Topic Study"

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

    def study_topic(self, topic: str, subject: str = ""):
        print_info(f"Fetching material for: {topic}")
        docs = self.rag.retrieve(
            f"explain {topic} concept theory examples {subject}",
            top_k=TOP_K_DOCS,
            subject_filter=subject or None,
        )

        material_note = (
            f"Use the reference material below as primary source."
            if docs else
            "⚠ No uploaded material found — answering from general knowledge."
        )
        if docs:
            print_info(f"Using {len(docs)} chunk(s) from uploaded material.")
        else:
            print_warning("No relevant material — using model knowledge.")

        chain = (
            RunnablePassthrough()
            | RunnableLambda(lambda x: {
                "exam":          x["exam"],
                "topic":         x["topic"],
                "subject":       x["subject"] or "General",
                "material_note": x["material_note"],
                "context":       ("### Reference Material:\n" + _fmt(x["docs"])) if x["docs"] else "",
              })
            | STUDY_PROMPT
            | self.llm
            | self.parser
        )
        response = chain.invoke({
            "exam": self.exam, "topic": topic, "subject": subject,
            "material_note": material_note, "docs": docs,
        })
        sources = [{"source": d.metadata.get("source","?"), "score": "—"} for d in docs]
        print_ai_response(response, sources or None)

        # Follow-up loop
        while confirm("Ask a follow-up question on this topic?"):
            fq   = get_text("Follow-up question")
            fdocs = self.rag.retrieve(fq, top_k=3, subject_filter=subject or None)
            fchain = (
                RunnablePassthrough()
                | RunnableLambda(lambda x: {
                    "exam":    x["exam"], "topic": x["topic"],
                    "context": ("Reference:\n" + _fmt(x["docs"])) if x["docs"] else "",
                    "question": x["question"],
                  })
                | FOLLOWUP_PROMPT
                | self.llm
                | self.parser
            )
            print_ai_response(
                fchain.invoke({"exam": self.exam, "topic": topic,
                               "docs": fdocs, "question": fq}),
                [{"source": d.metadata.get("source","?"), "score":"—"} for d in fdocs] or None,
            )

    def interactive(self):
        print_section("📖 Topic Study Mode")
        console.print("[dim]Deep-dive into any JEE/NEET topic. Type 'back' to exit.[/dim]\n")
        while True:
            subject = get_text("Subject (Physics/Chemistry/Math/Biology or blank)")
            topic   = get_text("Topic to study")
            if topic.lower() in ("back", "exit"):
                break
            self.study_topic(topic, subject)