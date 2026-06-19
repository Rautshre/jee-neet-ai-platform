"""Doubt solver agent - Langchain LCEL RAG chain
    chain : retriever | format_docs | ChatPromptTemplate |LLM | StrOutputParser
    Clearly flags when answering from uploaded materials vs model knowledge.
    """
    
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.documents import Document
from typing import List

from rag.engine import RAGEngine
from utils.llm_client import get_llm
from utils.console_ui import (console, print_section, print_ai_response, print_info, print_warning, get_text)
from config.settings import SIMILARITY_THRESHOLD, TOP_K_DOCS

def _format_docs(docs: List[Document]) -> str:
    """Format retrieved LangChain Documents into a context block"""
    if not docs:
        return ""
    return "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('source', '?')}]"
        f"Page: {d.metadata.get('page', '?')}]\n {d.page_content}"
        for d in docs
    )

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert {exam} tutor specialising in {subject}. "
     "Use the reference material below as your primary source. "
     "If material doesn't fully cover the question, supplement with your own knowledge "
     "but clearly say 'Based on my own knowledge:'. "
     "Be precise, step-by-step, and exam-focused.\n\n"
     "### Reference Material:\n{context}"),
    ("human", "{question}")
])  

NO_CONTEXT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert {exam} tutor. "
     "⚠ No uploaded study material found — answering from general knowledge. "
     "State this clearly at the start. Be precise and exam-focused."),
    ("human", "{question}"),
])

class DoubtSolverAgent:
    name = "Doubt Solver"
    
    def __init__(self, rag: RAGEngine, exam: str = "JEE"):
        self.rag = rag
        self.exam = exam
    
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
    
    def solve(self, question: str, subject: str = "") -> str:
        print_info("Searching knowledge base ...")
        
        docs = self.rag.retrieve(question, top_k=TOP_K_DOCS, subject_filter=subject or None)
        if docs:
            print_info(f"found {len(docs)} relevant chunk(s) in uploaded materials.")
            
            chain = (
                RunnablePassthrough()
                | RunnableLambda(lambda x: {
                    "exam": x["exam"],
                    "subject": x["subject"],
                    "context": _format_docs(x["docs"]),
                    "question": x["question"],
                })
                | RAG_PROMPT
                | self.llm
                | self.parser
            )
            
            response = chain.invoke({
                "exam": self.exam,
                "subject": subject,
                "docs": docs,
                "question": question,
            })
        
        else:
            print_warning("No relevant uploaded material — answering from model knowledge.")
            
            chain = (
                RunnablePassthrough()
                | RunnableLambda(lambda x: {
                    "exam": x["exam"],
                    "subject": x["subject"],
                })
                | NO_CONTEXT_PROMPT
                | self.llm
                | self.parser
            )    
            response = chain.invoke({
                "exam": self.exam,
                "question": question
            })
            
        sources = [{"source": d.metadata.get("source","?"),
                    "score":  "—"} for d in docs]
        print_ai_response(response, sources if sources else None)
        return response    
    
    def interactive(self):
        print_section("📚 Doubt Solver")
        console.print("[dim]Ask any JEE/NEET doubt. Type 'back' to return.[/dim]\n")
        subject = get_text("Subject (Physics/Chemistry/Math/Biology or blank)")
        while True:
            q = get_text("\n❓ Your question")
            if q.lower() in ("back", "exit", "quit"):
                break
            self.solve(q, subject)