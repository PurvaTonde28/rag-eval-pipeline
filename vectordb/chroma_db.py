import chromadb

client = chromadb.PersistentClient("./chroma_db")

def store_chunks(collection_name, chunks, embeddings):

    collection = client.get_or_create_collection(collection_name)

    collection.add(
    ids=[c.metadata["chunk_id"] for c in chunks],
    documents=[c.page_content for c in chunks],
    embeddings=embeddings,  # was embeddings.tolist()
    metadatas=[c.metadata for c in chunks],
)
    return collection