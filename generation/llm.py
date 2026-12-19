from config import GROQ_API_KEY, GOOGLE_API_KEY, GROQ_MODEL, GEMINI_MODEL

_llm = None


def get_llm():
    """Groq as primary, Gemini as automatic fallback (if both keys are set)."""
    global _llm
    if _llm is not None:
        return _llm

    models = []
    if GROQ_API_KEY:
        from langchain_groq import ChatGroq
        models.append(ChatGroq(model=GROQ_MODEL, temperature=0, api_key=GROQ_API_KEY))
    if GOOGLE_API_KEY:
        from langchain_google_genai import ChatGoogleGenerativeAI
        models.append(ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0, google_api_key=GOOGLE_API_KEY))

    if not models:
        raise RuntimeError("Set GROQ_API_KEY and/or GOOGLE_API_KEY in your .env file.")

    _llm = models[0].with_fallbacks(models[1:]) if len(models) > 1 else models[0]
    return _llm