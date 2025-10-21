from typing import List, Dict
from config import Config
import torch

class LLM:
    def __init__(self):
        self.provider = Config.LLM_PROVIDER
        
        if self.provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(api_key=Config.OPENAI_API_KEY)
            self.model = Config.LLM_MODEL
            print(f"Using OpenAI model: {self.model}")
        else:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            print(f"Loading local model: {Config.LOCAL_LLM_MODEL}")
            self.tokenizer = AutoTokenizer.from_pretrained(Config.LOCAL_LLM_MODEL)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                Config.LOCAL_LLM_MODEL,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True
            )
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device)
            print(f"Local model loaded on {self.device}")
        
    def generate_response(self, query: str, context: List[Dict], 
                         chat_history: List[Dict] = None) -> str:
        
        context_text = "\n\n".join([
            f"[Source: {ctx['source']}]\n{ctx['text'][:300]}" 
            for ctx in context
        ])
        
        if self.provider == "openai":
            return self._generate_openai(query, context_text, chat_history)
        else:
            return self._generate_local(query, context_text, chat_history)
    
    def _generate_openai(self, query: str, context_text: str, 
                        chat_history: List[Dict] = None) -> str:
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
    
    def _generate_local(self, query: str, context_text: str, 
                       chat_history: List[Dict] = None) -> str:
        
        history_text = ""
        if chat_history and len(chat_history) > 0:
            recent_history = chat_history[-4:]
            history_text = "\n".join([
                f"Previous Q: {h['content']}" if h['role'] == 'user' 
                else f"Previous A: {h['content'][:100]}..." 
                for h in recent_history
            ])
            history_text = f"\nConversation history:\n{history_text}\n\n"
        
        prompt = f"""Answer the question based on the context provided. Be specific and cite sources.

Context from documents:
{context_text}
{history_text}
Question: {query}

Answer:"""
        
        try:
            inputs = self.tokenizer(
                prompt, 
                return_tensors="pt", 
                max_length=512, 
                truncation=True
            ).to(self.device)
            
            outputs = self.model.generate(
                **inputs,
                max_length=300,
                min_length=50,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                num_beams=2,
                early_stopping=True
            )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            if not response or len(response.strip()) < 10:
                response = "Based on the provided documents, " + response
            
            return response
            
        except Exception as e:
            return f"Error generating response: {str(e)}"