from dotenv import load_dotenv
load_dotenv()

from langchain_community.embeddings import FastEmbedEmbeddings
import chromadb

# Same local model as embedding.py -- storage and query vectors must come
# from the same model/dimensionality to be comparable. No API key, no
# rate limit, no key rotation needed anymore.
query_embedder = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
client = chromadb.PersistentClient(path="./chroma_db")

def search(question, collection_name="fixed_size_chunking", k=3):
    collection = client.get_collection(collection_name)
    query_embedding = query_embedder.embed_query(question)
    results = collection.query(query_embeddings=[query_embedding], n_results=k)
    return results


if __name__ == "__main__":
    question = "What is the value equation mentioned in this toolkit?"
    results = search(question)
    for i, doc in enumerate(results["documents"][0]):
        print(f"--- Match {i+1} ---")
        print(doc)
        print()