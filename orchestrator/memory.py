"""
Intelligent Memory System for Agent Learning
Uses vector database to store and retrieve past experiences.
"""
import os, json, sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
import uuid

# Add parent directory to Python path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import chromadb
    from sentence_transformers import SentenceTransformer
    MEMORY_AVAILABLE = True
except ImportError:
    print("Warning: chromadb and sentence-transformers not installed. Memory will be disabled.")
    MEMORY_AVAILABLE = False

class AgentMemory:
    """Intelligent memory system for storing and retrieving agent experiences"""
    
    def __init__(self, memory_dir: str = "artifacts/memory"):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        
        if not MEMORY_AVAILABLE:
            self.enabled = False
            return
            
        self.enabled = True
        self.client = chromadb.PersistentClient(path=str(self.memory_dir))
        
        # Create or get collection
        try:
            self.collection = self.client.get_collection("agent_experiences")
        except:
            self.collection = self.client.create_collection("agent_experiences")
        
        # Initialize sentence transformer for embeddings
        try:
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            print(f"Warning: Could not load sentence transformer: {e}")
            self.enabled = False
    
    def store_experience(self, task: str, actions: List[Dict], result: Dict, success: bool, 
                        user_id: Optional[str] = None) -> str:
        """Store a task experience for future learning"""
        if not self.enabled:
            return ""
        
        experience_id = str(uuid.uuid4())
        experience = {
            "id": experience_id,
            "task": task,
            "actions": actions,
            "result": result,
            "success": success,
            "user_id": user_id,
            "timestamp": datetime.now().isoformat(),
            "action_count": len(actions)
        }
        
        # Store in vector database
        try:
            # Create embedding from task description
            embedding = self.embedder.encode(task).tolist()
            
            # Store in ChromaDB
            self.collection.add(
                embeddings=[embedding],
                documents=[json.dumps(experience)],
                metadatas=[{
                    "success": success,
                    "action_count": len(actions),
                    "user_id": user_id or "unknown"
                }],
                ids=[experience_id]
            )
            
            # Also store in JSON file for backup
            backup_file = self.memory_dir / f"{experience_id}.json"
            with open(backup_file, 'w') as f:
                json.dump(experience, f, indent=2)
                
            print(f"Stored experience {experience_id} with {len(actions)} actions")
            return experience_id
            
        except Exception as e:
            print(f"Error storing experience: {e}")
            return ""
    
    def get_similar_experiences(self, current_task: str, limit: int = 3) -> List[Dict]:
        """Find similar past experiences to learn from"""
        if not self.enabled:
            return []
        
        try:
            # Create embedding for current task
            query_embedding = self.embedder.encode(current_task).tolist()
            
            # Search for similar experiences
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit,
                where={"success": True}  # Only successful experiences
            )
            
            experiences = []
            for i, doc in enumerate(results['documents'][0]):
                if doc:
                    experience = json.loads(doc)
                    experiences.append(experience)
            
            print(f"Found {len(experiences)} similar experiences")
            return experiences
            
        except Exception as e:
            print(f"Error retrieving similar experiences: {e}")
            return []
    
    def get_task_patterns(self) -> Dict[str, Any]:
        """Analyze patterns in successful tasks"""
        if not self.enabled:
            return {}
        
        try:
            # Get all successful experiences
            results = self.collection.get(
                where={"success": True},
                limit=100
            )
            
            patterns = {
                "total_experiences": len(results['documents']),
                "common_actions": {},
                "task_categories": {},
                "avg_actions_per_task": 0
            }
            
            total_actions = 0
            for doc in results['documents']:
                if doc:
                    experience = json.loads(doc)
                    total_actions += experience.get('action_count', 0)
                    
                    # Count common actions
                    for action in experience.get('actions', []):
                        action_type = action.get('function', 'unknown')
                        patterns['common_actions'][action_type] = patterns['common_actions'].get(action_type, 0) + 1
            
            if patterns['total_experiences'] > 0:
                patterns['avg_actions_per_task'] = total_actions / patterns['total_experiences']
            
            return patterns
            
        except Exception as e:
            print(f"Error analyzing patterns: {e}")
            return {}
    
    def clear_memory(self):
        """Clear all stored experiences"""
        if not self.enabled:
            return
        
        try:
            # Delete collection
            self.client.delete_collection("agent_experiences")
            # Recreate empty collection
            self.collection = self.client.create_collection("agent_experiences")
            
            # Clear backup files
            for file in self.memory_dir.glob("*.json"):
                file.unlink()
                
            print("Memory cleared successfully")
            
        except Exception as e:
            print(f"Error clearing memory: {e}")

# Global memory instance
memory = AgentMemory()
