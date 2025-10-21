from openai import OpenAI
from typing import List, Dict
from config import Config

class LLM:
    def __init__(self, api_key: str = Config.OPENAI_API_KEY, 
                 model: str = Config.LLM_MODEL):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        
    def generate_response(self, query: str, context: List[Dict], 
                         chat_history: List[Dict] = None) -> str:
        """Generate response using LLM with context and chat history"""
        
        context_text = "\n\n".join([
            f"[Source: {ctx['source']}]\n{ctx['text']}" 
            for ctx in context
        ])
        
        system_prompt = """You are a helpful assistant specialized in income tax and budget matters. 
Answer questions based on the provided context from official documents. 
If the context doesn't contain relevant information, say so clearly.
Always cite the source documents when providing information."""
        
        messages = [{"role": "system", "content": system_prompt}]
        
        if chat_history:
            messages.extend(chat_history[-6:])
        
        user_message = f"""Context from documents:
{context_text}

Question: {query}

Please provide a detailed answer based on the context above. Include source references."""
        
        messages.append({"role": "user", "content": user_message})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=800
            )
            
            return response.choices[0].message.content
        
        except Exception as e:
            return f"Error generating response: {str(e)}"