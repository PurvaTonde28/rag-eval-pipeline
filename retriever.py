from dotenv import load_dotenv
load_dotenv()

import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
import chromadb
import time
import re

API_KEYS = [os.getenv(f"GEMINI_API_KEY_{i}") for i in range(1, 5)]
API_KEYS = [k for k in API_KEYS if k]
if not API_KEYS:
    raise RuntimeError("No GEMINI_API_KEY_1..4 found in .env")

key_index = 0

def get_query_embedder():
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=API_KEYS[key_index],
        task_type="RETRIEVAL_QUERY",
    )

query_embedder = get_query_embedder()
client = chromadb.PersistentClient(path="./chroma_db")

def rotate_key():
    global key_index, query_embedder
    key_index = (key_index + 1) % len(API_KEYS)
    query_embedder = get_query_embedder()
    print(f"  → retriever rotated to key #{key_index + 1}/{len(API_KEYS)}")

def embed_query_with_retry(question, max_retries=15):
    for attempt in range(max_retries):
        try:
            return query_embedder.embed_query(question)
        except GoogleGenerativeAIError as e:
            if "RESOURCE_EXHAUSTED" in str(e):
                rotate_key()
                time.sleep(2)
            else:
                raise  # e.g. invalid key — surfaces immediately instead of retrying blindly
    raise RuntimeError(f"Failed to embed query after cycling all keys: {question}")

def search(question, collection_name="fixed_size_chunking", k=3):
    collection = client.get_collection(collection_name)
    query_embedding = embed_query_with_retry(question)
    results = collection.query(query_embeddings=[query_embedding], n_results=k)
    time.sleep(1)
    return results


if __name__ == "__main__":
    question = "What is the value equation mentioned in this toolkit?"
    results = search(question)
    for i, doc in enumerate(results["documents"][0]):
        print(f"--- Match {i+1} ---")
        print(doc)
        print()