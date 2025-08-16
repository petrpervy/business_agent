"""
Learning and Improvement System
Analyzes task patterns and optimizes agent performance over time.
"""
import os, json, sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from collections import defaultdict, Counter

# Add parent directory to Python path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrator.memory import memory
from orchestrator.intelligence import AdaptiveBehavior

class PerformanceAnalyzer:
    """Analyzes agent performance and identifies improvement opportunities"""
    
    def __init__(self):
        self.performance_metrics = defaultdict(list)
        
    def analyze_performance_trends(self, days: int = 7) -> Dict[str, Any]:
        """Analyze performance trends over time"""
        cutoff_date = datetime.now() - timedelta(days=days)
        
        # Get recent experiences
        recent_experiences = []
        if memory.enabled:
            try:
                # This would need to be implemented in memory class
                # For now, we'll use a simplified approach
                pass
            except Exception as e:
                print(f"Error getting recent experiences: {e}")
        
        # Calculate metrics
        metrics = {
            "total_tasks": len(recent_experiences),
            "success_rate": 0.0,
            "avg_actions_per_task": 0.0,
            "avg_completion_time": 0.0,
            "common_failure_patterns": [],
            "efficiency_trend": "stable"
        }
        
        if recent_experiences:
            successful_tasks = [exp for exp in recent_experiences if exp.get('success')]
            metrics["success_rate"] = len(successful_tasks) / len(recent_experiences)
            metrics["avg_actions_per_task"] = sum(exp.get('action_count', 0) for exp in recent_experiences) / len(recent_experiences)
        
        return metrics
    
    def identify_optimization_opportunities(self) -> List[Dict[str, Any]]:
        """Identify specific opportunities for optimization"""
        opportunities = []
        
        # Analyze common patterns
        patterns = memory.get_task_patterns()
        
        if patterns.get('common_actions'):
            # Find overused actions
            action_counts = patterns['common_actions']
            avg_actions = patterns.get('avg_actions_per_task', 0)
            
            for action, count in action_counts.items():
                if count > avg_actions * 2:  # More than 2x average
                    opportunities.append({
                        "type": "overused_action",
                        "action": action,
                        "count": count,
                        "suggestion": f"Consider optimizing {action} usage - it's used {count} times"
                    })
        
        # Add general optimization suggestions
        opportunities.extend([
            {
                "type": "general",
                "suggestion": "Implement action batching for common sequences",
                "priority": "medium"
            },
            {
                "type": "general", 
                "suggestion": "Add more specific selectors to reduce wait times",
                "priority": "high"
            },
            {
                "type": "general",
                "suggestion": "Cache successful navigation paths",
                "priority": "medium"
            }
        ])
        
        return opportunities

class TaskTemplateGenerator:
    """Generates reusable task templates from successful experiences"""
    
    def __init__(self):
        self.templates = {}
        
    def extract_template_from_experience(self, experience: Dict) -> Optional[Dict]:
        """Extract a reusable template from a successful experience"""
        if not experience.get('success'):
            return None
            
        actions = experience.get('actions', [])
        if len(actions) < 2:
            return None
            
        # Identify common patterns
        template = {
            "name": f"template_{experience['id'][:8]}",
            "description": experience['task'],
            "category": self._categorize_task(experience['task']),
            "actions": actions,
            "success_rate": 1.0,
            "usage_count": 1,
            "created_from": experience['id']
        }
        
        return template
    
    def _categorize_task(self, task: str) -> str:
        """Categorize task based on content"""
        task_lower = task.lower()
        
        if any(word in task_lower for word in ['search', 'find', 'look for']):
            return "search"
        elif any(word in task_lower for word in ['book', 'reserve', 'order']):
            return "booking"
        elif any(word in task_lower for word in ['fill', 'form', 'submit']):
            return "form_filling"
        elif any(word in task_lower for word in ['navigate', 'go to', 'visit']):
            return "navigation"
        else:
            return "general"
    
    def suggest_template_for_task(self, task: str) -> Optional[Dict]:
        """Suggest a template for a new task"""
        similar_experiences = memory.get_similar_experiences(task, limit=5)
        
        if not similar_experiences:
            return None
            
        # Find the most similar successful experience
        best_match = None
        best_score = 0
        
        for exp in similar_experiences:
            if exp.get('success'):
                # Simple similarity score (could be improved with embeddings)
                task_words = set(task.lower().split())
                exp_words = set(exp['task'].lower().split())
                similarity = len(task_words.intersection(exp_words)) / len(task_words.union(exp_words))
                
                if similarity > best_score:
                    best_score = similarity
                    best_match = exp
        
        if best_match and best_score > 0.3:  # 30% similarity threshold
            return self.extract_template_from_experience(best_match)
        
        return None

class AdaptiveLearning:
    """Implements adaptive learning based on performance feedback"""
    
    def __init__(self, openai_client):
        self.client = openai_client
        self.performance_analyzer = PerformanceAnalyzer()
        self.template_generator = TaskTemplateGenerator()
        self.adaptive_behavior = AdaptiveBehavior(openai_client)
        
    def learn_from_task_execution(self, task: str, actions: List[Dict], 
                                 results: List[Dict], success: bool, 
                                 execution_time: float, user_id: Optional[str] = None) -> Dict[str, Any]:
        """Learn from a completed task execution"""
        
        # Store experience in memory
        experience_id = memory.store_experience(task, actions, results, success, user_id)
        
        # Extract learning insights
        insights = self.adaptive_behavior.get_learning_insights(task, actions, results, success)
        
        # Generate template if successful
        template = None
        if success:
            experience = {
                "id": experience_id,
                "task": task,
                "actions": actions,
                "success": success
            }
            template = self.template_generator.extract_template_from_experience(experience)
        
        # Update performance metrics
        self.performance_analyzer.performance_metrics["execution_times"].append(execution_time)
        self.performance_analyzer.performance_metrics["success_rates"].append(1.0 if success else 0.0)
        
        return {
            "experience_id": experience_id,
            "insights": insights,
            "template_generated": template is not None,
            "performance_impact": self._calculate_performance_impact(success, execution_time)
        }
    
    def _calculate_performance_impact(self, success: bool, execution_time: float) -> str:
        """Calculate the performance impact of a task execution"""
        if success and execution_time < 30:  # Fast and successful
            return "positive"
        elif success and execution_time > 120:  # Slow but successful
            return "neutral"
        elif not success:
            return "negative"
        else:
            return "neutral"
    
    def get_optimization_recommendations(self) -> List[Dict[str, Any]]:
        """Get recommendations for optimizing agent performance"""
        recommendations = []
        
        # Analyze performance trends
        trends = self.performance_analyzer.analyze_performance_trends()
        
        if trends["success_rate"] < 0.8:
            recommendations.append({
                "type": "success_rate",
                "priority": "high",
                "message": f"Success rate is {trends['success_rate']:.1%}. Consider improving error handling.",
                "action": "review_failed_tasks"
            })
        
        if trends["avg_actions_per_task"] > 10:
            recommendations.append({
                "type": "efficiency",
                "priority": "medium", 
                "message": f"Average {trends['avg_actions_per_task']:.1f} actions per task. Consider optimizing workflows.",
                "action": "analyze_action_patterns"
            })
        
        # Get optimization opportunities
        opportunities = self.performance_analyzer.identify_optimization_opportunities()
        recommendations.extend(opportunities)
        
        return recommendations
    
    def adapt_strategy_based_on_learning(self, task: str) -> Dict[str, Any]:
        """Adapt strategy based on learned patterns"""
        
        # Check for similar templates
        template = self.template_generator.suggest_template_for_task(task)
        
        if template:
            return {
                "strategy": "template_based",
                "template": template,
                "confidence": 0.8,
                "reason": f"Using template based on similar successful task: {template['description']}"
            }
        
        # Get similar experiences for context
        similar_experiences = memory.get_similar_experiences(task, limit=3)
        
        if similar_experiences:
            return {
                "strategy": "experience_based",
                "similar_experiences": len(similar_experiences),
                "confidence": 0.6,
                "reason": f"Found {len(similar_experiences)} similar experiences to learn from"
            }
        
        return {
            "strategy": "exploratory",
            "confidence": 0.3,
            "reason": "No similar experiences found, using exploratory approach"
        }

class ContinuousImprovement:
    """Manages continuous improvement of the agent"""
    
    def __init__(self, openai_client):
        self.adaptive_learning = AdaptiveLearning(openai_client)
        self.improvement_log = []
        
    def run_improvement_cycle(self) -> Dict[str, Any]:
        """Run a complete improvement cycle"""
        
        # Get current performance metrics
        trends = self.adaptive_learning.performance_analyzer.analyze_performance_trends()
        
        # Get optimization recommendations
        recommendations = self.adaptive_learning.get_optimization_recommendations()
        
        # Prioritize recommendations
        high_priority = [r for r in recommendations if r.get('priority') == 'high']
        medium_priority = [r for r in recommendations if r.get('priority') == 'medium']
        
        improvement_plan = {
            "current_performance": trends,
            "high_priority_actions": high_priority,
            "medium_priority_actions": medium_priority,
            "estimated_impact": self._estimate_improvement_impact(recommendations)
        }
        
        # Log improvement cycle
        self.improvement_log.append({
            "timestamp": datetime.now().isoformat(),
            "plan": improvement_plan
        })
        
        return improvement_plan
    
    def _estimate_improvement_impact(self, recommendations: List[Dict]) -> Dict[str, Any]:
        """Estimate the potential impact of implementing recommendations"""
        
        impact = {
            "success_rate_improvement": 0.0,
            "efficiency_improvement": 0.0,
            "time_savings": 0.0
        }
        
        for rec in recommendations:
            if rec.get('type') == 'success_rate':
                impact["success_rate_improvement"] += 0.1  # 10% improvement
            elif rec.get('type') == 'efficiency':
                impact["efficiency_improvement"] += 0.15  # 15% improvement
                impact["time_savings"] += 30  # 30 seconds saved
        
        return impact
