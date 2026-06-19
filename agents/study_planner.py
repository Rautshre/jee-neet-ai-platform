"""
Study Plan Agent — LangChain LCEL chain
-----------------------------------------
• Algorithmic day-wise schedule based on PYQ weightage + weak topics
• LangChain chain for AI-powered study tips
"""

from datetime          import date, timedelta
from langchain_core.prompts        import ChatPromptTemplate
from langchain_core.output_parsers  import StrOutputParser
from langchain_core.runnables      import RunnablePassthrough, RunnableLambda

from utils.llm_client  import get_llm
from utils.console_ui  import (console, print_section, print_ai_response,
                                print_info, get_int, get_text, confirm,
                                build_table)
from config.settings   import (EXAM_SUBJECTS, HIGH_WEIGHTAGE,
                                HOURS_PER_DAY_DEFAULT, REVISION_BUFFER_DAYS)
from rich.table        import Table
from rich              import box


TIPS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert {exam} coach. Give 5 specific, actionable study tips "
     "for a student with {days} days remaining. Be concise and {exam}-exam specific."),
    ("human",
     "Weak topics: {weak_topics}. "
     "Give 5 tips to maximise marks in the remaining time."),
])


class StudyPlanAgent:
    name = "Study Planner"

    def __init__(self, exam: str = "JEE"):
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

    def _topic_weight(self, subject: str, topic: str) -> float:
        return 2.0 if topic in HIGH_WEIGHTAGE.get(self.exam, {}).get(subject, []) else 1.0

    def generate_plan(self, days_remaining: int, hours_per_day: int,
                      weak_topics: list = None, skip_topics: list = None) -> list:
        weak_set  = {t.lower() for t in (weak_topics  or [])}
        skip_set  = {t.lower() for t in (skip_topics  or [])}

        study_days  = max(1, days_remaining - REVISION_BUFFER_DAYS)
        total_hours = study_days * hours_per_day

        all_topics = [
            (subj, t)
            for subj, t_list in EXAM_SUBJECTS.get(self.exam, {}).items()
            for t in t_list
            if t.lower() not in skip_set
        ]

        weighted = []
        for subj, topic in all_topics:
            w = self._topic_weight(subj, topic)
            if topic.lower() in weak_set:
                w *= 1.5
            weighted.append((subj, topic, w))

        total_weight = sum(w for _, _, w in weighted)
        schedule, day_num, hour_bucket, today = [], 1, 0.0, date.today()

        for subj, topic, w in weighted:
            alloc   = round((w / total_weight) * total_hours, 1)
            remaining = alloc
            while remaining > 0 and day_num <= study_days:
                slot = min(hours_per_day - hour_bucket, remaining)
                if slot <= 0:
                    day_num += 1; hour_bucket = 0.0; continue
                schedule.append({
                    "day":         day_num,
                    "date":        (today + timedelta(days=day_num-1)).strftime("%d %b"),
                    "subject":     subj,
                    "topic":       topic,
                    "hours":       round(slot, 1),
                    "is_revision": False,
                    "notes":       "⭐ High Weightage" if self._topic_weight(subj,topic)==2.0 else "",
                })
                hour_bucket += slot; remaining -= slot
                if hour_bucket >= hours_per_day:
                    day_num += 1; hour_bucket = 0.0

        rev_start = study_days + 1
        rev_subjs = list(EXAM_SUBJECTS.get(self.exam, {}).keys())
        for i in range(REVISION_BUFFER_DAYS):
            d = rev_start + i
            schedule.append({
                "day": d,
                "date": (today + timedelta(days=d-1)).strftime("%d %b"),
                "subject": rev_subjs[i % len(rev_subjs)],
                "topic": "Full Revision",
                "hours": hours_per_day,
                "is_revision": True,
                "notes": "📖 Revision Day",
            })
        return schedule

    def display_plan(self, schedule: list):
        print_section("📅 Your Personalised Study Plan")
        t = Table(title=f"{self.exam} Study Schedule",
                  box=box.ROUNDED, show_header=True, header_style="bold cyan")
        for col, w in [("Day",4),("Date",8),("Subject",15),("Topic",28),("Hrs",5),("Notes",20)]:
            t.add_column(col, width=w)
        for e in schedule:
            style = "on dark_green" if e["is_revision"] else ""
            t.add_row(str(e["day"]), e["date"], e["subject"],
                      e["topic"], str(e["hours"]), e["notes"], style=style)
        console.print(t)

        subj_hours: dict = {}
        for e in schedule:
            subj_hours[e["subject"]] = subj_hours.get(e["subject"], 0) + e["hours"]
        console.print(build_table(
            "Subject-wise Time Allocation",
            ["Subject", "Total Hours"],
            [(s, f"{h:.1f} hrs") for s, h in subj_hours.items()],
        ))
        total = sum(e["hours"] for e in schedule)
        print_info(f"Total: {total:.1f} hours over {schedule[-1]['day']} days.")

    def get_ai_tips(self, days: int, weak_topics: list) -> str:
        """LCEL chain for study tips — no RAG needed."""
        chain = (
            RunnablePassthrough()
            | RunnableLambda(lambda x: {
                "exam":        x["exam"],
                "days":        x["days"],
                "weak_topics": ", ".join(x["weak_topics"]) if x["weak_topics"] else "none mentioned",
              })
            | TIPS_PROMPT
            | self.llm
            | self.parser
        )
        return chain.invoke({"exam": self.exam, "days": days, "weak_topics": weak_topics})

    def interactive(self):
        print_section("📅 Study Plan Generator")
        days  = get_int("Days remaining until exam", 1, 365)
        hours = get_int(f"Study hours per day (default {HOURS_PER_DAY_DEFAULT})", 1, 18)
        console.print("[dim]Weak topics (comma-separated, or blank):[/dim]")
        weak  = [t.strip() for t in get_text("Weak topics").split(",") if t.strip()]
        console.print("[dim]Topics to skip / already mastered (comma-separated):[/dim]")
        skips = [t.strip() for t in get_text("Skip topics").split(",") if t.strip()]

        schedule = self.generate_plan(days, hours, weak, skips)
        self.display_plan(schedule)

        if confirm("Get AI-powered study tips?"):
            tips = self.get_ai_tips(days, weak)
            print_ai_response(tips)