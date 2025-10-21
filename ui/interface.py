import gradio as gr
from modules.rag_engine import RAGEngine
from typing import List, Tuple

class ChatInterface:
    def __init__(self):
        self.rag_engine = RAGEngine()
        self.last_query = ""
        self.last_response = ""
        self.last_sources = []
        
    def chat(self, message: str, history: List[List[str]]) -> Tuple[List[List[str]], str]:
        """Handle chat interaction"""
        if not message.strip():
            return history, ""
        
        response, sources = self.rag_engine.query(message)
        
        self.last_query = message
        self.last_response = response
        self.last_sources = sources
        
        sources_text = ""
        if sources:
            sources_text = f"\n\n**Sources:** {', '.join(sources)}"
        
        full_response = response + sources_text
        
        history.append([message, full_response])
        
        return history, ""
    
    def thumbs_up(self, history: List[List[str]]):
        """Handle positive feedback"""
        if self.last_query and self.last_response:
            self.rag_engine.log_feedback(
                self.last_query, 
                self.last_response, 
                "thumbs_up", 
                self.last_sources
            )
            return "✅ Thank you for your feedback!"
        return "No recent message to rate."
    
    def thumbs_down(self, history: List[List[str]]):
        """Handle negative feedback"""
        if self.last_query and self.last_response:
            self.rag_engine.log_feedback(
                self.last_query, 
                self.last_response, 
                "thumbs_down", 
                self.last_sources
            )
            return "✅ Thank you for your feedback!"
        return "No recent message to rate."
    
    def clear_chat(self):
        """Clear chat history"""
        self.rag_engine.reset_chat_history()
        self.last_query = ""
        self.last_response = ""
        self.last_sources = []
        return [], ""
    
    def build_interface(self) -> gr.Blocks:
        """Build the Gradio interface"""
        
        with gr.Blocks(title="Tax & Budget RAG Chatbot", theme=gr.themes.Soft()) as demo:
            gr.Markdown("# 📚 Tax & Budget Document Assistant")
            gr.Markdown("Ask questions about income tax acts and budget documents.")
            
            chatbot = gr.Chatbot(
                label="Chat History",
                height=500,
                show_label=True,
                bubble_full_width=False
            )
            
            with gr.Row():
                msg = gr.Textbox(
                    label="Your Question",
                    placeholder="Type your question here...",
                    scale=4,
                    lines=2
                )
            
            with gr.Row():
                submit_btn = gr.Button("Send", variant="primary", scale=1)
                clear_btn = gr.Button("Clear Chat", variant="secondary", scale=1)
            
            with gr.Row():
                thumbs_up_btn = gr.Button("👍 Helpful", scale=1)
                thumbs_down_btn = gr.Button("👎 Not Helpful", scale=1)
            
            feedback_msg = gr.Textbox(
                label="Feedback Status",
                interactive=False,
                show_label=False
            )
            
            submit_btn.click(
                fn=self.chat,
                inputs=[msg, chatbot],
                outputs=[chatbot, msg]
            )
            
            msg.submit(
                fn=self.chat,
                inputs=[msg, chatbot],
                outputs=[chatbot, msg]
            )
            
            clear_btn.click(
                fn=self.clear_chat,
                inputs=None,
                outputs=[chatbot, feedback_msg]
            )
            
            thumbs_up_btn.click(
                fn=self.thumbs_up,
                inputs=[chatbot],
                outputs=[feedback_msg]
            )
            
            thumbs_down_btn.click(
                fn=self.thumbs_down,
                inputs=[chatbot],
                outputs=[feedback_msg]
            )
            
            gr.Markdown("""
            ---
            **Instructions:**
            - Ask questions about tax regulations and budget information
            - View source documents in the response
            - Rate responses with thumbs up/down
            - Clear chat to start a new conversation
            """)
        
        return demo