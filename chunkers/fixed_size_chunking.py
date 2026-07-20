from langchain_text_splitters import RecursiveCharacterTextSplitter

def fixed_chunking(docs, chunk_size=500, overlap=50):
    """
    Fixed-size chunking strategy.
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
                "chunk_strategy": "fixed"
            }

            chunks.append(chunk)

    return chunks
