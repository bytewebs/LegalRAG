import os
from config import Config
from modules.vector_store import VectorStore
from ui.interface import ChatInterface
from indexer import index_documents

def main():
    """Main application entry point"""
    print("=" * 60)
    print("Tax & Budget RAG Chatbot - Starting...")
    print("=" * 60)
    
    vector_store = VectorStore()
    
    if not vector_store.collection_exists():
        print("\nNo indexed documents found. Starting indexing process...")
        success = index_documents()
        if not success:
            print("\n⚠️  Warning: No documents indexed.")
            print("Please add PDF files to the data/pdfs directory and restart.")
            print("The chatbot will start anyway, but won't have any data to query.")
    else:
        print("\n✅ Found existing document index.")
    
    print("\nStarting Gradio interface...")
    
    chat_interface = ChatInterface()
    demo = chat_interface.build_interface()
    
    print(f"\n{'=' * 60}")
    print("🚀 Chatbot is ready!")
    print(f"{'=' * 60}")
    print(f"Access the interface at: http://localhost:{Config.GRADIO_SERVER_PORT}")
    print(f"{'=' * 60}\n")
    
    demo.launch(
        server_name=Config.GRADIO_SERVER_NAME,
        server_port=Config.GRADIO_SERVER_PORT,
        share=False
    )

if __name__ == "__main__":
    main()