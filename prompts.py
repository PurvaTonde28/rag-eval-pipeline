RAG_PROMPT = """Answer the question using ONLY the context below.
If the context doesn't contain the answer, say so clearly.

Context:
{context}

Question:
{question}
"""

RAG_PROMPT_WITH_HISTORY = """Answer the question using ONLY the context below.
If the context doesn't contain the answer, say so clearly.

The conversation history is provided only so you can understand what pronouns
or follow-up phrasing ("it", "that", "what about page 5") refer to. Do NOT
treat the history itself as a source of facts -- every factual claim in your
answer must still come from the context below, not from earlier answers.

Conversation history:
{history}

Context:
{context}

Question:
{question}
"""

QUERY_REWRITE_PROMPT = """Given the conversation history and a follow-up question, rewrite the follow-up into a standalone question that can be understood without the history.

Rules:
- If the follow-up is already standalone and doesn't depend on prior context, return it EXACTLY as-is.
- Do not answer the question. Do not add any explanation, prefix, or quotes.
- Return ONLY the rewritten question, nothing else.

Conversation history:
{history}

Follow-up question:
{question}

Standalone question:"""