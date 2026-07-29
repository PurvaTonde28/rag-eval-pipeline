import chromadb

client = chromadb.PersistentClient("./chroma_db")


def store_chunks(collection_name, chunks, embeddings, reset=False):

    if reset:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(collection_name)

    collection.add(
        ids=[c.metadata["chunk_id"] for c in chunks],
        documents=[c.page_content for c in chunks],
        embeddings=embeddings,
        metadatas=[c.metadata for c in chunks],
    )

    return collection