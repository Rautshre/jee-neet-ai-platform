"""
Mock Test Agent — LangChain LCEL chain
---------------------------------------
Chain: retriever → ChatPromptTemplate (JSON output) → LLM → StrOutputParser → JSON parse
Generates JEE/NEET-pattern MCQs, evaluates answers, shows solutions, tracks score.
"""

import re, json
from langchain_core.prompts        import ChatPromptTemplate
from langchain_core.output_parsers  import StrOutputParser
from langchain_core.runnables      import RunnablePassthrough, RunnableLambda
from langchain_core.documents      import Document
from typing import List

from rag.engine       import RAGEngine
from utils.llm_client import get_llm
from utils.console_ui import (console, print_section, print_ai_response,
                               print_info, print_warning, print_success,
                               print_error, get_text, get_int, confirm,
                               build_table)
from config.settings  import TOP_K_DOCS
from rich.panel       import Panel


def _fmt(docs: List[Document]) -> str:
    return "\n---\n".join(d.page_content for d in docs[:3]) if docs else ""


MCQ_WITH_CONTEXT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert {exam} question setter for {subject}. "
     "Use the reference material below to generate exam-quality MCQs.\n"
     "{pattern_note}\n\n"
     "Reference Material:\n{context}\n\n"
     "Output ONLY a valid JSON array — no markdown, no explanation:\n"
     '[{{"q":"...","options":{{"A":"...","B":"...","C":"...","D":"..."}},'
     '"answer":"A","solution":"..."}}]'),
    ("human", "Generate exactly {num_q} MCQs on '{topic}' ({subject}) for {exam}."),
])

MCQ_NO_CONTEXT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert {exam} question setter for {subject}. "
     "⚠ No uploaded material — generate from your own knowledge.\n"
     "{pattern_note}\n\n"
     "Output ONLY a valid JSON array — no markdown, no explanation:\n"
     '[{{"q":"...","options":{{"A":"...","B":"...","C":"...","D":"..."}},'
     '"answer":"A","solution":"..."}}]'),
    ("human", "Generate exactly {num_q} MCQs on '{topic}' ({subject}) for {exam}."),
])


class MockTestAgent:
    name = "Mock Test"

    def __init__(self, rag: RAGEngine, exam: str = "JEE"):
        self.rag    = rag
        self.exam   = exam

    # ── Question generation ────────────────────────────────────────────────────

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

    def _parse_questions(self, raw: str) -> list:
        try:
            raw = re.sub(r"```json|```", "", raw).strip()
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception as e:
            print_warning(f"JSON parse error: {e}")
        return []

    def _generate_questions(self, topic: str, subject: str, num_q: int = 10) -> list:
        docs = self.rag.retrieve(
            f"{topic} {subject} question problem",
            top_k=TOP_K_DOCS,
            subject_filter=subject or None,
        )
        pattern_note = (
            "JEE pattern: 4 options, single correct, +4 correct / -1 wrong."
            if self.exam == "JEE" else
            "NEET pattern: 4 options, single correct, +4 correct / -1 wrong."
        )

        if docs:
            print_info(f"Basing questions on {len(docs)} uploaded chunk(s).")
            chain = (
                RunnablePassthrough()
                | RunnableLambda(lambda x: {
                    "exam":         x["exam"],
                    "subject":      x["subject"],
                    "topic":        x["topic"],
                    "num_q":        x["num_q"],
                    "pattern_note": x["pattern_note"],
                    "context":      _fmt(x["docs"]),
                  })
                | MCQ_WITH_CONTEXT_PROMPT
                | self.llm
                | self.parser
            )
        else:
            print_warning("No uploaded material — using model knowledge for questions.")
            chain = (
                RunnablePassthrough()
                | RunnableLambda(lambda x: {
                    "exam":         x["exam"],
                    "subject":      x["subject"],
                    "topic":        x["topic"],
                    "num_q":        x["num_q"],
                    "pattern_note": x["pattern_note"],
                  })
                | MCQ_NO_CONTEXT_PROMPT
                | self.llm
                | self.parser
            )

        raw = chain.invoke({
            "exam": self.exam, "subject": subject, "topic": topic,
            "num_q": num_q, "pattern_note": pattern_note, "docs": docs,
        })
        return self._parse_questions(raw)

    # ── Test runner ────────────────────────────────────────────────────────────
    def run_test(self, questions: list) -> dict:
        correct = wrong = skipped = 0
        for i, q in enumerate(questions, 1):
            console.print(f"\n[bold cyan]Q{i}.[/bold cyan] {q.get('q','N/A')}")
            for k, v in q.get("options", {}).items():
                console.print(f"  [yellow]{k}.[/yellow] {v}")

            ans         = get_text("Your answer (A/B/C/D or S to skip)").upper().strip()
            correct_ans = q.get("answer","?").upper()
            solution    = q.get("solution","No solution provided.")

            if ans == "S":
                skipped += 1
                console.print("⏭ Skipped")
            elif ans == correct_ans:
                correct += 1
                console.print("[green]✓ Correct![/green]")
            else:
                wrong += 1
                console.print(f"[red]✗ Wrong[/red] — Correct answer: [bold]{correct_ans}[/bold]")

            if confirm("Show solution?"):
                console.print(Panel(solution, title="📖 Solution",
                                    border_style="blue", padding=(0,1)))

        return {"correct": correct, "wrong": wrong,
                "skipped": skipped, "total": len(questions)}

    def display_score(self, score: dict):
        marks  = score["correct"] * 4 - score["wrong"]
        pct    = (score["correct"] / score["total"] * 100) if score["total"] else 0
        rows   = [
            ("Total Questions", score["total"]),
            ("✓ Correct",       score["correct"]),
            ("✗ Wrong",         score["wrong"]),
            ("⏭ Skipped",       score["skipped"]),
            ("Score (marks)",   marks),
            ("Accuracy",        f"{pct:.1f}%"),
        ]
        console.print(build_table("🏆 Test Result", ["Metric", "Value"], rows))
        if pct >= 75:   print_success("Excellent! Keep it up.")
        elif pct >= 50: print_info("Good attempt. Review wrong answers.")
        else:           print_warning("Needs improvement. Focus on weak areas.")

    # ── Interactive ────────────────────────────────────────────────────────────
    def interactive(self):
        print_section("📝 Mock Test")
        console.print("[dim]AI-generated MCQs in JEE/NEET pattern.[/dim]\n")
        subject  = get_text("Subject (Physics/Chemistry/Math/Biology)")
        topic    = get_text("Topic (or 'full' for mixed syllabus)")
        num_q    = get_int("Number of questions", 5, 40)
        print_info("Generating questions…")
        questions = self._generate_questions(topic, subject, num_q)
        if not questions:
            print_error("Failed to generate questions. Check your API key / network.")
            return
        print_success(f"{len(questions)} questions ready. Starting test…\n")
        score = self.run_test(questions)
        self.display_score(score)