from typing import List, Dict, Any
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
import tiktoken

class ContextManager:
    """Manages the context window with auto-trimming and priority-based eviction"""
    
    def __init__(self, max_tokens: int = 2000, model_name: str = "gpt-3.5-turbo"):
        self.max_tokens = max_tokens
        self.encoding = tiktoken.encoding_for_model(model_name if "gpt" in model_name else "gpt-3.5-turbo")

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))

    def manage_context(self, 
                       system_prompt: str, 
                       preferences: Dict[str, str], 
                       history: List[BaseMessage], 
                       relevant_memories: List[str]) -> List[BaseMessage]:
        """
        Builds the context window based on priority:
        1. Combined System Instruction (Prompt + Prefs + Memories)
        2. Recent Conversation History
        """
        
        # Combine all system-level context into ONE string to satisfy Gemini's requirement
        combined_system_parts = [system_prompt]
        
        if preferences:
            pref_str = "User Preferences: " + ", ".join([f"{k}: {v}" for k, v in preferences.items()])
            combined_system_parts.append(pref_str)

        if relevant_memories:
            mem_str = "Context from memory:\n" + "\n".join(relevant_memories)
            combined_system_parts.append(mem_str)

        combined_system_text = "\n\n".join(combined_system_parts)
        
        context = [SystemMessage(content=combined_system_text)]
        current_tokens = self.count_tokens(combined_system_text)
        
        # History (Trim from oldest if necessary)
        history_to_add = []
        for msg in reversed(history):
            msg_tokens = self.count_tokens(msg.content)
            if current_tokens + msg_tokens < self.max_tokens:
                history_to_add.insert(0, msg)
                current_tokens += msg_tokens
            else:
                break # Limit reached
        
        return context + history_to_add
