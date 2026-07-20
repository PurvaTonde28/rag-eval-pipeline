from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
import time
import re

embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    task_type="RETRIEVAL_DOCUMENT",
)

def create_embeddings(chunks, batch_size=20, max_retries=5):
    texts = [doc.page_content for doc in chunks]

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        for attempt in range(max_retries):
            try:
                batch_embeddings = embeddings_model.embed_documents(batch)
                all_embeddings.extend(batch_embeddings)
                break
            except GoogleGenerativeAIError as e:  # <-- was ClientError, now matches what's actually raised
                if "RESOURCE_EXHAUSTED" in str(e):
                    match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)", str(e))
                    wait_time = int(match.group(1)) + 5 if match else 60
                    print(f"Rate limit hit. Waiting {wait_time}s before retrying batch {i}...")
                    time.sleep(wait_time)
                else:
                    raise
        else:
            raise RuntimeError(f"Failed to embed batch starting at index {i} after {max_retries} retries")

        time.sleep(2)

    return all_embeddings

