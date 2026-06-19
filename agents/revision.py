"""
Revision Agent — LangChain LCEL chain
---------------------------------------
Flashcard-style Q&A using RAG + LLM.
Chain: retriever → ChatPromptTemplate (JSON flashcards) → LLM → StrOutputParser → parse
Tracks hard cards and offers re-attempt.
"""

import re, json
from langchain_core.prompts        import ChatPromptTemplate
from langchain_core.output_parsers  import StrOutputParser
from langchain_core.runnables      import RunnablePassthrough, RunnableLambda
from langchain_core.documents      import Document
from typing import List

from rag.engine       import RAGEngine
from utils.llm_client import get_llm
from utils.console_ui import (console, print_section, print_info,
                               print_warning, print_success, get_text,
                               get_int, confirm)
from config.settings  import TOP_K_DOCS


def _fmt(docs: List[Document]) -> str:
    return "\n---\n".join(d.page_content for d in docs[:3]) if docs else ""


FLASHCARD_WITH_CTX_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a {exam} revision coach. "
     "Use the reference material below to create flashcards.\n\n"
     "Reference:\n{context}\n\n"
     "Output ONLY a valid JSON array — no markdown:\n"
     '[{{"q":"...","a":"..."}}]'),
    ("human",
     "Generate exactly {num} flashcard Q&A pairs for '{topic}' ({subject}) for {exam}."),
])

FLASHCARD_NO_CTX_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a {exam} revision coach. "
     "⚠ No uploaded material — generating from general knowledge.\n\n"
     "Output ONLY a valid JSON array — no markdown:\n"
     '[{{"q":"...","a":"..."}}]'),
    ("human",
     "Generate exactly {num} flashcard Q&A pairs for '{topic}' ({subject}) for {exam}."),
])


class RevisionAgent:
    name = "Quick Revision"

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

    def _generate_flashcards(self, topic: str, subject: str, num: int) -> list:
        docs = self.rag.retrieve(
            f"{topic} key points facts definitions {subject}",
            top_k=TOP_K_DOCS,
            subject_filter=subject or None,
        )

        if docs:
            print_info(f"Using {len(docs)} uploaded chunk(s) for flashcards.")
            chain = (
                RunnablePassthrough()
                | RunnableLambda(lambda x: {
                    "exam":    x["exam"], "topic": x["topic"],
                    "subject": x["subject"] or "General",
                    "num":     x["num"], "context": _fmt(x["docs"]),
                  })
                | FLASHCARD_WITH_CTX_PROMPT
                | self.llm
                | self.parser
            )
        else:
            print_warning("No uploaded material — using model knowledge.")
            chain = (
                RunnablePassthrough()
                | RunnableLambda(lambda x: {
                    "exam":    x["exam"], "topic": x["topic"],
                    "subject": x["subject"] or "General", "num": x["num"],
                  })
                | FLASHCARD_NO_CTX_PROMPT
                | self.llm
                | self.parser
            )

        raw = chain.invoke({
            "exam": self.exam, "topic": topic,
            "subject": subject, "num": num, "docs": docs,
        })
        try:
            raw   = re.sub(r"```json|```", "", raw).strip()
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception as e:
            print_warning(f"Parse error: {e}")
        return []

    def _run_cards(self, cards: list) -> list:
        """Show cards one by one. Return list of hard cards."""
        hard = []
        for i, card in enumerate(cards, 1):
            console.print(f"\n[bold cyan]Card {i}/{len(cards)}[/bold cyan]")
            console.print(f"[bold]Q:[/bold] {card.get('q','N/A')}")
            input("  ↵ Press Enter to reveal answer…")
            console.print(f"[bold green]A:[/bold green] {card.get('a','N/A')}")
            if not confirm("Did you know this?"):
                hard.append(card)
        return hard

    def run_revision(self, topic: str, subject: str, num: int = 10):
        print_info("Generating flashcards…")
        cards = self._generate_flashcards(topic, subject, num)
        if not cards:
            print_warning("Could not generate flashcards. Check API key / network.")
            return

        hard = self._run_cards(cards)
        console.print(
            f"\n[bold]Done![/bold] "
            f"{len(cards)-len(hard)}/{len(cards)} known."
        )
        if hard:
            print_warning(f"{len(hard)} hard card(s):")
            for c in hard:
                console.print(f"  • {c['q']}")
            if confirm("Re-attempt hard cards?"):
                self._run_cards(hard)

    def interactive(self):
        print_section("🔁 Quick Revision Mode")
        console.print("[dim]Flashcard-style revision from your uploaded material.[/dim]\n")
        while True:
            subject = get_text("Subject (Physics/Chemistry/Math/Biology or blank)")
            topic   = get_text("Topic to revise (or 'back')")
            if topic.lower() in ("back", "exit"):
                break
            num = 10
            try:
                raw = get_text("Number of flashcards (default 10)")
                if raw.strip():
                    num = int(raw)
            except ValueError:
                pass
            self.run_revision(topic, subject, num)