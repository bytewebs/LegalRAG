import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # API Configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    # Model Configuration
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    LLM_MODEL = "gpt-4o"
    
    # Vector DB Configuration
    VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "./data/vector_db")
    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "tax_documents")
    
    # PDF Configuration
    PDF_DIR = os.getenv("PDF_DIR", "./data/pdfs")
    
    # RAG Configuration
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    TOP_K_RESULTS = 3
    
    # Logging Configuration
    LOG_DIR = "./logs"
    CHAT_LOG_FILE = os.path.join(LOG_DIR, "chat_history.csv")
    FEEDBACK_LOG_FILE = os.path.join(LOG_DIR, "feedback.csv")
    
    # Gradio Configuration
    GRADIO_SERVER_NAME = "0.0.0.0"
    GRADIO_SERVER_PORT = 7860