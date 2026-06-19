"""
Console UI helpers using Rich for beautiful terminal output.
"""
from rich.console import Console
from rich.panel   import Panel
from rich.table   import Table
from rich.text    import Text
from rich.rule    import Rule
from rich.prompt  import Prompt, IntPrompt, Confirm
from rich         import box
from rich.markdown import Markdown

console = Console()

# ─── Banners ─────────────────────────────────────────────────────────────────
BANNER = r"""
     _ _____ _____      _   _ _____ _____  _____ 
    | | ____| ____|    | \ | | ____| ____|_   _|
 _  | |  _| |  _|     |  \| |  _| |  _|   | |  
| |_| | |___| |___    | |\  | |___| |___   | |  
 \___/|_____|_____|   |_| \_|_____|_____|  |_|  
         Multi-Agent AI Study Platform
"""

def print_banner():
    console.print(Panel(BANNER, style="bold cyan", border_style="bright_blue"))
    console.print("[dim]Powered by RAG + LangChain + HuggingFace[/dim]\n")

def print_section(title: str):
    console.print(Rule(f"[bold yellow]{title}[/bold yellow]"))

def print_success(msg: str):
    console.print(f"[bold green]✓[/bold green]  {msg}")

def print_error(msg: str):
    console.print(f"[bold red]✗[/bold red]  {msg}")

def print_info(msg: str):
    console.print(f"[bold cyan]ℹ[/bold cyan]  {msg}")

def print_warning(msg: str):
    console.print(f"[bold yellow]⚠[/bold yellow]  {msg}")

def print_ai_response(response: str, sources: list = None):
    """Pretty-print an AI answer with optional source citations."""
    console.print(Panel(
        Markdown(response),
        title="[bold green]🤖 AI Tutor[/bold green]",
        border_style="green",
        padding=(1, 2),
    ))
    if sources:
        console.print("[dim]📚 Sources consulted:[/dim]")
        seen = set()
        for s in sources:
            key = s["source"]
            if key not in seen:
                console.print(f"   [cyan]• {key}[/cyan]  [dim](score: {s['score']})[/dim]")
                seen.add(key)

def print_menu(title: str, options: list):
    """Print a numbered menu and return user choice."""
    console.print(f"\n[bold yellow]{title}[/bold yellow]")
    for i, opt in enumerate(options, 1):
        console.print(f"  [cyan]{i}.[/cyan] {opt}")
    console.print()

def get_choice(prompt: str, choices: list) -> str:
    return Prompt.ask(f"[bold]{prompt}[/bold]", choices=choices)

def get_int(prompt: str, min_val: int = 1, max_val: int = 100) -> int:
    while True:
        try:
            val = IntPrompt.ask(f"[bold]{prompt}[/bold]")
            if min_val <= val <= max_val:
                return val
            console.print(f"[red]Please enter between {min_val}–{max_val}[/red]")
        except Exception:
            pass

def get_text(prompt: str) -> str:
    return Prompt.ask(f"[bold cyan]{prompt}[/bold cyan]")

def confirm(prompt: str) -> bool:
    return Confirm.ask(f"[bold]{prompt}[/bold]")

def build_table(title: str, columns: list, rows: list) -> Table:
    t = Table(title=title, box=box.ROUNDED, show_header=True,
              header_style="bold magenta")
    for col in columns:
        t.add_column(col)
    for row in rows:
        t.add_row(*[str(v) for v in row])
    return t
