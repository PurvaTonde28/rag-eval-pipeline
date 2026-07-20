from langchain_text_splitters import RecursiveCharacterTextSplitter

def large_chunks(docs, chunk_size=1200, overlap=0):
    """
    Large chunk strategy.
    - Bigger chunks
    - No overlap
    Used as a baseline for evaluation.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )

    chunks = []

    for doc in docs:

        split_docs = splitter.split_documents([doc])

        for i, chunk in enumerate(split_docs):

            chunk.metadata = {
                **doc.metadata,
                "chunk_id": f"{doc.metadata['source']}-p{doc.metadata['page']}-{i}",
                "chunk_strategy": "large"
            }

            chunks.append(chunk)

    return chunks
