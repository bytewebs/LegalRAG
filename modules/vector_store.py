import chromadb
from chromadb.config import Settings
from typing import List, Dict
from config import Config
import os

class VectorStore:
    def __init__(self, persist_directory: str = Config.VECTOR_DB_PATH, 
                 collection_name: str = Config.COLLECTION_NAME):
        
        if not os.path.exists(persist_directory):
            os.makedirs(persist_directory)
        
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        self.collection_name = collection_name
        self.collection = None
        
    def create_collection(self):
        """Create or get collection"""
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
            print(f"Loaded existing collection: {self.collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"Created new collection: {self.collection_name}")
    
    def add_documents(self, documents: List[Dict[str, str]], embeddings: List[List[float]]):
        """Add documents with embeddings to the collection"""
        if not self.collection:
            self.create_collection()
        
        ids = [f"doc_{i}" for i in range(len(documents))]
        texts = [doc["text"] for doc in documents]
        metadatas = [{"source": doc["source"], "chunk_id": doc["chunk_id"]} 
                     for doc in documents]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        print(f"Added {len(documents)} documents to vector store")
    
    def query(self, query_embedding: List[float], top_k: int = Config.TOP_K_RESULTS) -> Dict:
        """Query the vector store"""
        if not self.collection:
            self.create_collection()
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        return results
    
    def collection_exists(self) -> bool:
        """Check if collection exists and has documents"""
        try:
            collection = self.client.get_collection(name=self.collection_name)
            count = collection.count()
            return count > 0
        except:
            return False