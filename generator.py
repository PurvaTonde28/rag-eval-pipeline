from dotenv import load_dotenv
load_dotenv()

from prompts import RAG_PROMPT, RAG_PROMPT_WITH_HISTORY, QUERY_REWRITE_PROMPT
from groq import Groq
from retriever import search

client = Groq()

# Truncate each historical turn so a long earlier answer can't balloon the
# prompt as the conversation goes on -- bounds token/rate-limit usage.
HISTORY_TURN_CHAR_LIMIT = 500


def _format_history(history):
    lines = []
    for m in history:
        speaker = "User" if m["role"] == "user" else "Assistant"
        content = m["content"]
        if len(content) > HISTORY_TURN_CHAR_LIMIT:
            content = content[:HISTORY_TURN_CHAR_LIMIT] + "..."
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


def rewrite_query(question, history):
    """Turn a follow-up ("what about that?") into a standalone question
    for retrieval, using conversation history. Costs one extra LLM call --
    only invoked when there IS history, and fails safe: if the rewrite call
    errors or rate-limits, we fall back to the raw question rather than
    breaking the chat."""
    if not history:
        return question

    prompt = QUERY_REWRITE_PROMPT.format(
        history=_format_history(history),
        question=question,
    )
    try:
        completion = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,  # mechanical rewrite, not creative -- keep it deterministic
        )
        rewritten = completion.choices[0].message.content.strip()
        return rewritten if rewritten else question
    except Exception as e:
        print(f"[rewrite_query] failed, falling back to raw question: {e}")
        return question


def generate_answer(question, collection_name="fixed_size_chunking", k=3, history=None):
    # Retrieval uses the REWRITTEN standalone question (better recall on
    # follow-ups). The answer prompt below still uses the ORIGINAL question,
    # so the model responds to what the user actually typed, not a paraphrase.
    retrieval_query = rewrite_query(question, history)

    results = search(retrieval_query, collection_name, k)
    chunks = results["documents"][0]
    context = "\n---\n".join(chunks)

    if history:
        prompt = RAG_PROMPT_WITH_HISTORY.format(
            history=_format_history(history),
            context=context,
            question=question,
        )
    else:
        prompt = RAG_PROMPT.format(context=context, question=question)

    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
    )

    return completion.choices[0].message.content, chunks


if __name__ == "__main__":
    question = "What is the value equation mentioned in this toolkit?"
    answer, sources = generate_answer(question)
    print("ANSWER:")
    print(answer)
    print("\nBASED ON CHUNKS:")
    for s in sources:
        print(f"- {s[:100]}...")