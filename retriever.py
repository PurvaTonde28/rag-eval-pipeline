from dotenv import load_dotenv
load_dotenv()

import chromadb
from embedding import embedder

# Reuses the ONE shared model instance from embedding.py -- previously this
# file loaded its own separate copy (query_embedder = FastEmbedEmbeddings(...)),
# meaning two full copies of the same ~150-200MB model sat in memory for the
# entire life of the process, before a single document was ever uploaded.
client = chromadb.PersistentClient(path="./chroma_db")

def search(question, collection_name="fixed_size_chunking", k=3):
    collection = client.get_collection(collection_name)
    query_embedding = embedder.embed_query(question)
    results = collection.query(query_embeddings=[query_embedding], n_results=k)
    return results


if __name__ == "__main__":
    question = "What is the value equation mentioned in this toolkit?"
    results = search(question)
    for i, doc in enumerate(results["documents"][0]):
        print(f"--- Match {i+1} ---")
        print(doc)
        print()