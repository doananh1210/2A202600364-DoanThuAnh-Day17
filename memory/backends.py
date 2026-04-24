import json
import os
from typing import List, Dict, Any, Optional
from datetime import datetime
import redis
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

# Mock Redis with persistent file storage for Long-term preferences
# Acts like a real Redis by storing and returning strings
class MockRedis:
    def __init__(self, filename="long_term_prefs.json"):
        self.filename = filename
        if os.path.exists(self.filename):
            try:
                with open(self.filename, 'r', encoding='utf-8') as f:
                    self.data = json.load(f)
            except:
                self.data = {}
        else:
            self.data = {}

    def set(self, key, value):
        # If value is a string that looks like JSON, parse it to store as a pretty object in the file
        try:
            stored_value = json.loads(value)
        except:
            stored_value = value
            
        self.data[key] = stored_value
        with open(self.filename, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def get(self, key):
        value = self.data.get(key)
        if value is None:
            return None
        # Return as string to mimic real Redis for the rest of the code
        if isinstance(value, (dict, list)):
            return json.dumps(value)
        return str(value)

    def exists(self, key):
        return key in self.data

class MemoryBackend:
    """Base class for memory backends"""
    def save(self, key: str, value: Any):
        pass
    def load(self, key: str) -> Any:
        pass

class ShortTermMemory(MemoryBackend):
    """Session-based buffer memory using a simple list"""
    def __init__(self):
        self.history: List[BaseMessage] = []
    
    def add_interaction(self, user_query: str, ai_response: str):
        self.history.append(HumanMessage(content=user_query))
        self.history.append(AIMessage(content=ai_response))
    
    def get_context(self) -> List[BaseMessage]:
        return self.history

class LongTermMemory(MemoryBackend):
    """Persistent storage for user preferences using Redis (or Mock)"""
    def __init__(self, use_mock=True):
        if use_mock:
            self.client = MockRedis()
        else:
            try:
                self.client = redis.Redis(host='localhost', port=6379, decode_responses=True)
                self.client.ping()
            except:
                print("Redis connection failed, falling back to MockRedis")
                self.client = MockRedis()

    def set_preference(self, user_id: str, preference_key: str, value: str):
        key = f"user:{user_id}:prefs"
        raw_data = self.client.get(key)
        
        # Robust parsing for Mock or Real Redis
        if raw_data:
            try:
                prefs = json.loads(raw_data)
            except:
                prefs = {}
        else:
            prefs = {}
            
        prefs[preference_key] = value
        self.client.set(key, json.dumps(prefs))

    def get_preferences(self, user_id: str) -> Dict[str, str]:
        key = f"user:{user_id}:prefs"
        raw_data = self.client.get(key)
        if raw_data:
            try:
                return json.loads(raw_data)
            except:
                return {}
        return {}

class EpisodicMemory(MemoryBackend):
    """JSON-based log of past interactions (episodes)"""
    def __init__(self, file_path="episodic_log.json"):
        self.file_path = file_path
        if not os.path.exists(self.file_path):
            with open(self.file_path, 'w', encoding='utf-8') as f:
                json.dump([], f)

    def log_episode(self, user_id: str, query: str, response: str, metadata: Dict = None):
        episode = {
            "timestamp": datetime.now().isoformat(),
            "user_id": user_id,
            "query": query,
            "response": response,
            "metadata": metadata or {}
        }
        with open(self.file_path, 'r+', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except:
                data = []
            data.append(episode)
            f.seek(0)
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.truncate()

    def search_episodes(self, query_keyword: str) -> List[Dict]:
        with open(self.file_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
                return [e for e in data if query_keyword.lower() in e['query'].lower()]
            except:
                return []

class SemanticMemory(MemoryBackend):
    """Chroma-based vector store for semantic retrieval"""
    def __init__(self, collection_name="agent_memory"):
        import chromadb
        from chromadb.utils import embedding_functions
        
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name=collection_name, 
            embedding_function=self.embedding_fn
        )

    def add_memory(self, text: str, metadata: Dict, doc_id: str):
        self.collection.add(
            documents=[text],
            metadatas=[metadata],
            ids=[doc_id]
        )

    def query_memory(self, query_text: str, n_results: int = 3) -> List[Dict]:
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        return results
