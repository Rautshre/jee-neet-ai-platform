# 🎯 JEE/NEET Multi-Agent AI Study Platform

A powerful Python console application powered by LangChain that provides intelligent tutoring for JEE and NEET exam preparation. Uses RAG (Retrieval Augmented Generation) with free LLM APIs (Groq/Mistral).

---

## ✨ Features

### 8 Intelligent Agents
- **Doubt Solver** 💡 — RAG-powered Q&A on uploaded materials
- **Topic Study** 📖 — Deep-dive explanations with examples
- **Formula Sheet** 📐 — Auto-generate formula sheets per topic
- **Mock Test** 📝 — Unlimited MCQ generation with scoring
- **Study Planner** 📅 — AI-powered 60+ day study schedule
- **PYQ Analyser** 📊 — Previous year question trend analysis
- **Revision Flashcards** 🎴 — Spaced repetition flashcard system
- **PDF Manager** 📄 — Upload textbooks, create vector knowledge base

### Technology Stack
- **Framework**: LangChain (LCEL chains)
- **Vector Store**: ChromaDB (persistent local storage)
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2, local)
- **LLM**: Groq (free, fast) or Mistral AI (free fallback)
- **Retrieval**: Semantic similarity + BM25 hybrid search
- **Database**: File-based (extensible to SQLite/PostgreSQL)

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Free Groq API key: https://console.groq.com
- (Optional) Mistral API key: https://console.mistral.ai

### Installation

1. **Clone the repository**
```bash

```

2. **Create virtual environment**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Setup environment variables**
```bash
# Copy template
cp .env.example .env

# Edit .env and add your Groq API key
# Windows: notepad .env
# Mac/Linux: nano .env
```

Add your API key:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_actual_key_here
```

5. **Run the application**
```bash
python main.py
```

You should see: