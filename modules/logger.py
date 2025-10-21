import os
import csv
from datetime import datetime
from typing import List, Dict
from config import Config

class ChatLogger:
    def __init__(self, log_dir: str = Config.LOG_DIR):
        self.log_dir = log_dir
        self.chat_log_file = Config.CHAT_LOG_FILE
        self.feedback_log_file = Config.FEEDBACK_LOG_FILE
        
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        self._initialize_log_files()
    
    def _initialize_log_files(self):
        """Initialize CSV files with headers if they don't exist"""
        if not os.path.exists(self.chat_log_file):
            with open(self.chat_log_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['timestamp', 'query', 'response', 'sources'])
        
        if not os.path.exists(self.feedback_log_file):
            with open(self.feedback_log_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['timestamp', 'query', 'response', 'feedback', 'sources'])
    
    def log_chat(self, query: str, response: str, sources: List[str]):
        """Log a chat interaction"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        sources_str = '; '.join(sources)
        
        with open(self.chat_log_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, query, response, sources_str])
    
    def log_feedback(self, query: str, response: str, feedback: str, sources: List[str]):
        """Log user feedback"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        sources_str = '; '.join(sources)
        
        with open(self.feedback_log_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, query, response, feedback, sources_str])