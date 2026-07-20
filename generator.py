from dotenv import load_dotenv
load_dotenv()

from groq import Groq
from retriever import search

client = Groq()

def generate_answer(question, collection_name="fixed_size_chunking", k=3):
    results = search(question, collection_name, k)
    chunks = results["documents"][0]
    context = "\n---\n".join(chunks)

    prompt = f"""Answer the question using ONLY the context below. If the context doesn't contain the answer, say so clearly.

Context:
{context}

Question: {question}"""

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