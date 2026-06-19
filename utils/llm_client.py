"""
LLM Client — LangChain-based
------------------------------
Provides get_llm() which returns a cached LangChain ChatModel.
Supports Groq and Mistral AI (both free tier).

Provider selection: LLM_PROVIDER env var (groq | mistral)
Auto-fallback:      tries the other provider if primary key is missing.
"""

import os
from langchain_core.language_models.chat_models import BaseChatModel
from config.settings import (
    LLM_PROVIDER,
    GROQ_API_KEY, GROQ_MODEL,
    MISTRAL_API_KEY, MISTRAL_MODEL,
)

_llm_cache: dict = {}


def get_llm(temperature: float = 0.3) -> BaseChatModel:
    """
    Return a LangChain chat model (cached per temperature).
    Tries LLM_PROVIDER first, falls back to the other if key is missing.
    Raises EnvironmentError clearly if no key is configured.
    """
    key = round(temperature, 2)
    if key in _llm_cache:
        return _llm_cache[key]

    order = [LLM_PROVIDER] + [p for p in ("groq", "mistral") if p != LLM_PROVIDER]

    for provider in order:
        if provider == "groq" and GROQ_API_KEY:
            from langchain_groq import ChatGroq
            print(f"  [LLM] Using Groq → {GROQ_MODEL}  (temp={temperature})")
            llm = ChatGroq(
                api_key=GROQ_API_KEY,
                model=GROQ_MODEL,
                temperature=temperature,
                max_tokens=1024,
            )
            _llm_cache[key] = llm
            return llm

        if provider == "mistral" and MISTRAL_API_KEY:
            from langchain_mistralai import ChatMistralAI
            print(f"  [LLM] Using Mistral AI → {MISTRAL_MODEL}  (temp={temperature})")
            llm = ChatMistralAI(
                api_key=MISTRAL_API_KEY,
                model=MISTRAL_MODEL,
                temperature=temperature,
                max_tokens=1024,
            )
            _llm_cache[key] = llm
            return llm

    raise EnvironmentError(
        "\n⚠  No LLM API key configured.\n"
        "  Groq (free, fast): https://console.groq.com   → set GROQ_API_KEY in .env\n"
        "  Mistral (free):    https://console.mistral.ai → set MISTRAL_API_KEY in .env\n"
    )