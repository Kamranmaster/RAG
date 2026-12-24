"""
llm.py - create the chat model (Groq) that writes the final answer.
"""

from langchain_groq import ChatGroq

from rag.config import GROQ_API_KEY, LLM_MAX_TOKENS, LLM_MODEL, LLM_TEMPERATURE


def get_llm(
    model_name: str = LLM_MODEL,
    temperature: float = LLM_TEMPERATURE,
    max_tokens: int = LLM_MAX_TOKENS,
) -> ChatGroq:
    """Return a ready-to-use Groq chat model."""
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API is not set. Add GROQ_API=<your key> to the .env file.")
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
