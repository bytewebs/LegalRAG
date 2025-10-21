import os
from typing import List, Dict
from PyPDF2 import PdfReader
from config import Config

class PDFLoader:
    def __init__(self, pdf_dir: str = Config.PDF_DIR):
        self.pdf_dir = pdf_dir
        
    def load_pdfs(self) -> List[Dict[str, str]]:
        """Load all PDFs from the directory and extract text"""
        documents = []
        
        if not os.path.exists(self.pdf_dir):
            os.makedirs(self.pdf_dir)
            print(f"Created PDF directory at {self.pdf_dir}. Please add PDFs.")
            return documents
        
        pdf_files = [f for f in os.listdir(self.pdf_dir) if f.endswith('.pdf')]
        
        if not pdf_files:
            print(f"No PDF files found in {self.pdf_dir}")
            return documents
        
        for pdf_file in pdf_files:
            pdf_path = os.path.join(self.pdf_dir, pdf_file)
            try:
                reader = PdfReader(pdf_path)
                text = ""
                
                for page_num, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                
                if text.strip():
                    documents.append({
                        "text": text,
                        "source": pdf_file,
                        "pages": len(reader.pages)
                    })
                    print(f"Loaded: {pdf_file} ({len(reader.pages)} pages)")
                    
            except Exception as e:
                print(f"Error loading {pdf_file}: {str(e)}")
        
        return documents
    
    def chunk_text(self, text: str, chunk_size: int = Config.CHUNK_SIZE, 
                   overlap: int = Config.CHUNK_OVERLAP) -> List[str]:
        """Split text into overlapping chunks"""
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end]
            
            if chunk.strip():
                chunks.append(chunk)
            
            start += chunk_size - overlap
        
        return chunks
    
    def process_documents(self) -> List[Dict[str, str]]:
        """Load PDFs and chunk them"""
        documents = self.load_pdfs()
        chunked_docs = []
        
        for doc in documents:
            chunks = self.chunk_text(doc["text"])
            for i, chunk in enumerate(chunks):
                chunked_docs.append({
                    "text": chunk,
                    "source": doc["source"],
                    "chunk_id": i
                })
        
        print(f"Processed {len(documents)} documents into {len(chunked_docs)} chunks")
        return chunked_docs