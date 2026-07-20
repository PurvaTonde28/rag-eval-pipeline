import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from dotenv import load_dotenv
load_dotenv()

from pdf_loader import load_pdfs
from cleaner import clean_documents

from chunkers.fixed_size_chunking import fixed_chunking
from chunkers.large_chunking import large_chunks
from chunkers.semantic_chunking import semantic_chunking

from embedding import create_embeddings

from vectordb.chroma_db import store_chunks


docs = load_pdfs()
docs = clean_documents(docs)
print(f"Loaded {len(docs)} pages") 

print(docs[1].page_content)
print(docs[1].metadata)

from chunkers.fixed_size_chunking import fixed_chunking
from chunkers.large_chunking import large_chunks
from chunkers.semantic_chunking import semantic_chunking

print("Starting chunking...")  
fixed = fixed_chunking(docs)
print(f"Fixed chunking done: {len(fixed)} chunks")  
large = large_chunks(docs)
print(f"Large chunking done: {len(large)} chunks") 
semantic = semantic_chunking(docs)
print(f"Semantic chunking done: {len(semantic)} chunks")  

strategies = {
    "fixed_size_chunking": fixed,
    "large_chunking": large,
    "semantic_chunking": semantic,
}

from embedding import create_embeddings
from vectordb.chroma_db import store_chunks

for name, chunks in strategies.items():
    print(f"Embedding {name}...") 
    embeddings = create_embeddings(chunks)
    print(f"Got {len(embeddings)} embeddings for {name}") 
    store_chunks(name, chunks, embeddings)
    print(f"{name}: {len(chunks)} chunks stored")

print("Pipeline completed successfully!")