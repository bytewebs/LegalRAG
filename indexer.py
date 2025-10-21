from modules.pdf_loader import PDFLoader
from modules.embedder import Embedder
from modules.vector_store import VectorStore

def index_documents():
    """Index all PDFs in the data directory"""
    print("Starting document indexing...")
    
    pdf_loader = PDFLoader()
    documents = pdf_loader.process_documents()
    
    if not documents:
        print("No documents to index. Please add PDFs to the data/pdfs directory.")
        return False
    
    embedder = Embedder()
    texts = [doc["text"] for doc in documents]
    embeddings = embedder.embed_texts(texts)
    
    vector_store = VectorStore()
    vector_store.create_collection()
    vector_store.add_documents(documents, embeddings)
    
    print("Indexing completed successfully!")
    return True

if __name__ == "__main__":
    index_documents()