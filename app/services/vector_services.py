from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

DB_DIR = "app/chormadb"

vector_store = Chroma(
    persist_directory=DB_DIR,
    embedding_function=embedding_model
)

def add_to_chroma(chunks):
    """
    Add document chunks to Chroma vector store.
    Filters out empty chunks to prevent embedding errors.
    """
    if not chunks:
        raise ValueError("No chunks provided to add to Chroma")
    
    # Filter out empty or very short chunks
    valid_chunks = [
        chunk for chunk in chunks 
        if chunk.page_content and len(chunk.page_content.strip()) > 0
    ]
    
    if not valid_chunks:
        raise ValueError("All chunks are empty after filtering")
    
    vector_store.add_documents(valid_chunks)
    vector_store.persist()
    