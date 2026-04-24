from typing import List, Dict
import re

class MemoryRouter:
    """Routes queries to appropriate memory backends based on intent"""
    
    @staticmethod
    def route(query: str) -> List[str]:
        """
        Determines which memory backends are relevant for the query.
        Returns a list of backend identifiers.
        """
        query_lower = query.lower()
        targets = ["buffer"] # Always include short-term context
        
        # Intent: User Preference (e.g., "I like...", "thích", "ghét", "dị ứng")
        if any(kw in query_lower for kw in ["like", "dislike", "prefer", "favorite", "thích", "ghét", "dị ứng", "ưu tiên"]):
            targets.append("redis")
            
        # Intent: Factual Recall or Past Interaction (e.g., "Remember...", "nhớ", "trước đây")
        if any(kw in query_lower for kw in ["remember", "last time", "before", "previously", "nhớ", "trước đây", "hồi nãy"]):
            targets.append("episodic")
            targets.append("semantic")
            
        # Intent: Complex concepts or technical confusion (Semantic retrieval)
        if len(query.split()) > 10 or any(kw in query_lower for kw in ["explain", "confused", "how does", "why"]):
            targets.append("semantic")
            
        return list(set(targets))
