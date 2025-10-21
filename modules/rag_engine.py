from typing import Dict, List, Tuple
from modules.embedder import Embedder
from modules.vector_store import VectorStore
from modules.llm import LLM
from modules.logger import ChatLogger
from config import Config

class RAGEngine:
    def __init__(self):
        self.embedder = Embedder()
        self.vector_store = VectorStore()
        self.llm = LLM()
        self.logger = ChatLogger()
        self.chat_history = []
        
    def query(self, user_query: str) -> Tuple[str, List[str]]:
        """Process a user query and return response with sources"""
        
        query_embedding = self.embedder.embed_query(user_query)
        
        results = self.vector_store.query(query_embedding, top_k=Config.TOP_K_RESULTS)
        
        context = []
        sources = []
        
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                metadata = results['metadatas'][0][i]
                context.append({
                    'text': doc,
                    'source': metadata['source'],
                    'chunk_id': metadata['chunk_id']
                })
                if metadata['source'] not in sources:
                    sources.append(metadata['source'])
        
        if not context:
            response = "I couldn't find relevant information in the documents to answer your question."
            sources = []
        else:
            response = self.llm.generate_response(user_query, context, self.chat_history)
        
        self.chat_history.append({"role": "user", "content": user_query})
        self.chat_history.append({"role": "assistant", "content": response})
        
        self.logger.log_chat(user_query, response, sources)
        
        return response, sources
    
    def log_feedback(self, query: str, response: str, feedback: str, sources: List[str]):
        """Log user feedback"""
        self.logger.log_feedback(query, response, feedback, sources)
    
    def reset_chat_history(self):
        """Reset chat history for new conversation"""
        self.chat_history = []