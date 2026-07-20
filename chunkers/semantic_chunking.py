from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import FastEmbedEmbeddings

def semantic_chunking(docs):
    """
    Semantic chunking strategy using embedding similarity.
    Uses a local model (fastembed) because SemanticChunker embeds every
    sentence individually — that's hundreds of calls per PDF, which blows
    past Gemini's free-tier rate limit fast. Local = no rate limit, no cost.
    """
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    splitter = SemanticChunker(embeddings=embeddings)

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