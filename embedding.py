from langchain_community.embeddings import FastEmbedEmbeddings

# Local model -- same one used by chunkers/semantic_chunking.py, so the whole
# pipeline (storage, query, and semantic chunk-boundary detection) now shares
# one consistent embedding space. No API key, no rate limit, no network call.
embedder = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

def create_embeddings(chunks, batch_size=256):
    texts = [doc.page_content for doc in chunks]

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_embeddings = embedder.embed_documents(batch)
        all_embeddings.extend(batch_embeddings)

    return all_embeddings