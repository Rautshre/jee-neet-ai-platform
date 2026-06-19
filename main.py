#!/usr/bin/env python3
"""
JEE / NEET Multi-Agent AI Study Platform
=========================================
Run:  python main.py

Stack: LangChain + Groq / Mistral AI (free) + ChromaDB + HuggingFace Embeddings

Agents
------
1. Topic Study    — deep-dive explanations (LCEL RAG chain)
2. Doubt Solver   — Q&A grounded in uploaded PDFs (LCEL RAG chain)
3. Formula Sheet  — instant formula sheets (LCEL chain)
4. Mock Test      — MCQ generation + evaluation (LCEL chain, JSON output)
5. Quick Revision — flashcard session (LCEL chain, JSON output)
6. Study Planner  — day-wise schedule + AI tips (LCEL chain)
7. PYQ Analyser   — previous year trend analysis (LCEL chain)
8. PDF Manager    — upload books / PYQs / papers into Chroma
"""

import sys, os
from pathlib import Path
from dotenv  import load_dotenv

load_dotenv()   # reads .env → GROQ_API_KEY / MISTRAL_API_KEY / LLM_PROVIDER

sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.prompt  import Prompt

from rag.engine       import RAGEngine
from agents           import (DoubtSolverAgent, StudyPlanAgent,
                               FormulaSheetAgent, MockTestAgent,
                               TopicStudyAgent, PYQAnalyserAgent,
                               PDFManagerAgent, RevisionAgent)
from utils.console_ui import (print_banner, print_section, print_info,
                               print_error, print_warning, console)
from config.settings  import GROQ_API_KEY, MISTRAL_API_KEY, LLM_PROVIDER

# ── Menu definition ───────────────────────────────────────────────────────────
MENU = [
    ("1", "📖  Study a Topic",           "topic"),
    ("2", "❓  Solve a Doubt",            "doubt"),
    ("3", "📐  Generate Formula Sheet",   "formula"),
    ("4", "📝  Take a Mock Test",         "mock"),
    ("5", "🔁  Quick Revision",          "revision"),
    ("6", "📅  Create Study Plan",        "plan"),
    ("7", "📊  Analyse PYQ Trends",       "pyq"),
    ("8", "📂  Manage PDFs / Upload",     "pdf"),
    ("9", "🔄  Switch Exam (JEE↔NEET)", "switch"),
    ("0", "🚪  Exit",                    "exit"),
]


def print_main_menu(exam: str):
    print_section(f"Main Menu  |  Exam: [bold cyan]{exam}[/bold cyan]  "
                  f"|  LLM: [bold green]{LLM_PROVIDER.upper()}[/bold green]")
    for key, label, _ in MENU:
        console.print(f"  [cyan]{key}.[/cyan] {label}")
    console.print()


def check_api_keys():
    if not GROQ_API_KEY and not MISTRAL_API_KEY:
        print_warning(
            "No API key found in .env!\n"
            "  Groq (free, fast): https://console.groq.com   → GROQ_API_KEY\n"
            "  Mistral (free):    https://console.mistral.ai → MISTRAL_API_KEY"
        )
        return False
    provider = "Groq" if GROQ_API_KEY and LLM_PROVIDER == "groq" else "Mistral AI"
    print_info(f"LLM provider: [bold green]{provider}[/bold green]")
    return True


def build_agents(rag: RAGEngine, exam: str) -> dict:
    return {
        "topic":    TopicStudyAgent(rag, exam),
        "doubt":    DoubtSolverAgent(rag, exam),
        "formula":  FormulaSheetAgent(rag, exam),
        "mock":     MockTestAgent(rag, exam),
        "revision": RevisionAgent(rag, exam),
        "plan":     StudyPlanAgent(exam),
        "pyq":      PYQAnalyserAgent(rag, exam),
        "pdf":      PDFManagerAgent(rag),
    }


def main():
    print_banner()
    check_api_keys()

    # ── Exam selection ─────────────────────────────────────────────────────────
    console.print("\n[bold]Select your exam:[/bold]")
    console.print("  [cyan]1.[/cyan] JEE (Main + Advanced)")
    console.print("  [cyan]2.[/cyan] NEET\n")
    exam = "JEE" if Prompt.ask("Choice", choices=["1","2"], default="1") == "1" else "NEET"
    print_info(f"Exam set to: [bold cyan]{exam}[/bold cyan]")

    # ── Initialise shared RAG engine ──────────────────────────────────────────
    print_info("Initialising LangChain RAG engine…")
    rag    = RAGEngine()
    agents = build_agents(rag, exam)

    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        print_main_menu(exam)
        choice = Prompt.ask(
            "[bold]Your choice[/bold]",
            choices=[k for k, _, _ in MENU],
        )
        action = next(a for k, _, a in MENU if k == choice)

        if action == "exit":
            console.print(
                "\n[bold cyan]Goodbye! Best of luck with your exam! 🎯[/bold cyan]"
            )
            break

        elif action == "switch":
            exam   = "NEET" if exam == "JEE" else "JEE"
            agents = build_agents(rag, exam)
            print_info(f"Switched to [bold cyan]{exam}[/bold cyan]")

        else:
            try:
                agents[action].interactive()
            except KeyboardInterrupt:
                console.print(
                    "\n[yellow]Interrupted — returning to main menu.[/yellow]"
                )
            except EnvironmentError as e:
                print_error(str(e))
            except Exception as e:
                print_error(f"Agent error: {e}")
                import traceback; traceback.print_exc()


if __name__ == "__main__":
    main()