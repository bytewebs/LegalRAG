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
        if self.last_query and self.last_response:
            self.rag_engine.log_feedback(
                self.last_query, 
                self.last_response, 
                "thumbs_up", 
                self.last_sources
            )
            return "feedback received"
        return "No recent message to rate."
    
    def thumbs_down(self, history: List[List[str]]):
        if self.last_query and self.last_response:
            self.rag_engine.log_feedback(
                self.last_query, 
                self.last_response, 
                "thumbs_down", 
                self.last_sources
            )
            return "feedback received"
        return "No recent message to rate."
    
    def clear_chat(self):
        self.rag_engine.reset_chat_history()
        self.last_query = ""
        self.last_response = ""
        self.last_sources = []
        return [], ""
    
    def build_interface(self) -> gr.Blocks:
        
        with gr.Blocks(
            title="LegalRAG",
            theme=gr.themes.Soft(),
            css="""
                body {
                    background-color: #f8f9fb;
                }
                #chat-container {
                    display: flex;
                    flex-direction: column;
                    justify-content: space-between;
                    align-items: center;
                    height: 95vh;
                    width: 100%;
                    max-width: 850px;
                    margin: auto;
                    background-color: white;
                    border-radius: 12px;
                    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
                    padding: 16px;
                }
                #chat-header {
                    font-size: 1.8em;
                    font-weight: bold;
                    text-align: center;
                    color: #2c3e50;
                    margin-bottom: 10px;
                }
                #chatbot {
                    flex-grow: 1;
                    width: 100%;
                    border: 1px solid #e0e0e0;
                    border-radius: 10px;
                    background-color: #f9fafb;
                    overflow-y: auto;
                    padding: 10px;
                    margin-bottom: 10px;
                }
                #input-row {
                    display: flex;
                    gap: 10px;
                    width: 100%;
                }
                #msg {
                    flex-grow: 1;
                    border-radius: 8px;
                }
                #feedback-row {
                    display: flex;
                    justify-content: center;
                    gap: 20px;
                    margin-top: 8px;
                }
                #feedback_msg {
                    text-align: center;
                    color: #2c3e50;
                    font-style: italic;
                    font-size: 0.9em;
                }
            """
        ) as demo:
            
            with gr.Column(elem_id="chat-container"):
                gr.Markdown("# Legal Assistant", elem_id="chat-header")
                gr.Markdown("Ask questions about Indian Income Tax Acts and Budget matters.")
                
                chatbot = gr.Chatbot(
                    label="Chat",
                    height=500,
                    show_label=False,
                    bubble_full_width=True,
                    elem_id="chatbot"
                )
                
                with gr.Row(elem_id="input-row"):
                    msg = gr.Textbox(
                        label="",
                        placeholder="Type your question here...",
                        lines=1,
                        scale=4,
                        elem_id="msg"
                    )
                    submit_btn = gr.Button("Send", variant="primary")
                    clear_btn = gr.Button("Clear", variant="secondary")
                
                with gr.Row(elem_id="feedback-row"):
                    thumbs_up_btn = gr.Button("👍 Helpful")
                    thumbs_down_btn = gr.Button("👎 Not Helpful")
                
                feedback_msg = gr.Textbox(
                    label="",
                    interactive=False,
                    show_label=False,
                    elem_id="feedback_msg"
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
            
        return demo
