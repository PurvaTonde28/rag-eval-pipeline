from langchain_experimental.text_splitter import SemanticChunker
from embedding import embedder

def semantic_chunking(docs):
    """
    Semantic chunking strategy using embedding similarity.
    Reuses the ONE shared embedder from embedding.py -- previously this
    created a brand new FastEmbedEmbeddings instance on every call, meaning
    a second full copy of the model got loaded into memory every time this
    strategy was built.
    """
    splitter = SemanticChunker(embeddings=embedder)

    chunks = []
    for doc in docs:
        split_docs = splitter.split_documents([doc])
        for i, chunk in enumerate(split_docs):
            chunk.metadata = {
                **doc.metadata,
                "chunk_id": f"{doc.metadata['source']}-p{doc.metadata['page']}-{i}",
                "chunk_strategy": "semantic"
            }
            chunks.append(chunk)

    return chunks