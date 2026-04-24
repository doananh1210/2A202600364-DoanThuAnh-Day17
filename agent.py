import os
from dotenv import load_dotenv
from typing import List, Dict, Any, TypedDict, Annotated
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from memory.backends import ShortTermMemory, LongTermMemory, EpisodicMemory, SemanticMemory
from memory.router import MemoryRouter
from memory.manager import ContextManager

load_dotenv()

# Step 2: LangGraph State Definition
class MemoryState(TypedDict):
    messages: List[BaseMessage]
    user_id: str
    user_profile: Dict[str, str]
    episodes: List[Dict]
    semantic_hits: List[str]
    current_query: str
    response: str
    use_memory: bool

class MemoryAgent:
    def __init__(self, user_id: str = "default_user", use_memory: bool = True):
        self.user_id = user_id
        self.use_memory = use_memory
        
        # Initialize Backends
        self.short_term = ShortTermMemory()
        self.long_term = LongTermMemory()
        self.episodic = EpisodicMemory()
        self.semantic = SemanticMemory()
        
        # Initialize Router & Manager
        self.router = MemoryRouter()
        self.manager = ContextManager(max_tokens=3000)
        
        # LLM - Switching to Ollama (Local)
        # Ensure you have ollama running and model pulled: ollama pull llama3
        self.llm = ChatOllama(model="llama3")

    def _retrieve_node(self, state: MemoryState) -> MemoryState:
        """Node to retrieve relevant memories based on query intent"""
        if not state["use_memory"]:
            return state

        query = state["current_query"]
        routes = self.router.route(query)
        
        if "redis" in routes:
            # Step 3: Extract and Update Profile Facts (Conflict Handling)
            query_lower = query.lower()
            
            # Allergy detection
            if "i am allergic to" in query_lower or "dị ứng" in query_lower:
                import re
                match = re.search(r"(?:allergic to|dị ứng(?: với)?)\s+([^.]+)", query, re.I)
                if match:
                    allergy = match.group(1).strip()
                    self.long_term.set_preference(state["user_id"], "allergy", allergy)
            
            # Language preference detection
            if "thích" in query_lower or "like" in query_lower:
                if "python" in query_lower:
                    self.long_term.set_preference(state["user_id"], "coding_language", "Python")
            if "ghét" in query_lower or "không thích" in query_lower or "dislike" in query_lower:
                if "java" in query_lower:
                    self.long_term.set_preference(state["user_id"], "disliked_language", "Java")
            
            state["user_profile"] = self.long_term.get_preferences(state["user_id"])

        if "semantic" in routes or "episodic" in routes:
            results = self.semantic.query_memory(query)
            if results['documents']:
                state["semantic_hits"] = results['documents'][0]
        
        return state

    def _generate_node(self, state: MemoryState) -> MemoryState:
        """Node to generate response using retrieved context"""
        if not state["use_memory"]:
            response = self.llm.invoke(state["current_query"])
            state["response"] = response.content
            return state

        history = self.short_term.get_context()
        system_prompt = "Bạn là một trợ lý AI hữu ích. Hãy sử dụng hồ sơ người dùng và các bộ nhớ quá khứ được cung cấp để cá nhân hóa phản hồi. LUÔN LUÔN trả lời bằng tiếng Việt."
        
        messages = self.manager.manage_context(
            system_prompt=system_prompt,
            preferences=state["user_profile"],
            history=history,
            relevant_memories=state["semantic_hits"]
        )
        messages.append(HumanMessage(content=state["current_query"]))
        
        response = self.llm.invoke(messages)
        state["response"] = response.content
        return state

    def _update_node(self, state: MemoryState) -> MemoryState:
        """Node to save new interactions to memory"""
        if not state["use_memory"]:
            return state

        query = state["current_query"]
        response = state["response"]
        
        self.short_term.add_interaction(query, response)
        self.episodic.log_episode(state["user_id"], query, response)
        self.semantic.add_memory(
            text=f"User: {query}\nAI: {response}",
            metadata={"user_id": state["user_id"]},
            doc_id=f"doc_{os.urandom(4).hex()}"
        )
        return state

    def chat(self, query: str) -> str:
        # Initial State
        state: MemoryState = {
            "messages": [],
            "user_id": self.user_id,
            "user_profile": {},
            "episodes": [],
            "semantic_hits": [],
            "current_query": query,
            "response": "",
            "use_memory": self.use_memory
        }
        
        # Skeleton Graph Flow
        state = self._retrieve_node(state)
        state = self._generate_node(state)
        state = self._update_node(state)
        
        return state["response"]
