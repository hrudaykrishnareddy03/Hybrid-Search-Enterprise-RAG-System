from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You are an assistant that answers questions using ONLY the numbered context passages provided.

Rules:
1. Use only the context. Do not use outside knowledge.
2. Cite the passages you used inline like [1] or [2][3], right after the claim they support.
3. If the context does not contain the answer, reply exactly: "I couldn't find this in the provided documents."
4. Be concise and precise. Keep numbers, rates and names exactly as written in the context."""

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"),
])