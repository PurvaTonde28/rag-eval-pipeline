import chromadb

client = chromadb.PersistentClient("./chroma_db")


def reset_collection(collection_name):
    """Delete the collection if it exists -- used to guarantee a strategy
    that hasn't been rebuilt for the current document set is EMPTY, never
    stale data from a previous upload."""
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass


def has_data(collection_name):
    """True if this strategy has already been built for the current
    document set. Used to decide whether /query needs to lazily build it
    first."""
    try:
        return client.get_collection(collection_name).count() > 0
    except Exception:
        return False


def store_chunks(collection_name, chunks, embeddings, reset=False):

    if reset:
        reset_collection(collection_name)

    collection = client.get_or_create_collection(collection_name)

    collection.add(
        ids=[c.metadata["chunk_id"] for c in chunks],
        documents=[c.page_content for c in chunks],
        embeddings=embeddings,
        metadatas=[c.metadata for c in chunks],
    )

    return collection