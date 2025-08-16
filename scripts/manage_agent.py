"""
Agent Management Script
Monitor, control, and get insights from the intelligent agent.
"""
import os, sys, asyncio, json
from pathlib import Path

# Add parent directory to Python path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrator.responses_bridge import get_agent_insights
from orchestrator.memory import memory
from orchestrator.learning import ContinuousImprovement
from openai import OpenAI

def print_banner():
    """Print management interface banner"""
    print("=" * 60)
    print("🤖 INTELLIGENT AGENT MANAGEMENT CONSOLE")
    print("=" * 60)
    print()

def print_menu():
    """Print main menu options"""
    print("📋 Available Commands:")
    print("1. 📊 Show Agent Insights")
    print("2. 🧠 Memory Statistics")
    print("3. 📈 Performance Analysis")
    print("4. 🔧 Run Improvement Cycle")
    print("5. 🧹 Clear Memory")
    print("6. 🎯 Test Task Execution")
    print("7. 📋 Show Recent Experiences")
    print("8. ❌ Exit")
    print()

async def show_agent_insights():
    """Display comprehensive agent insights"""
    print("📊 Fetching agent insights...")
    
    try:
        insights = await get_agent_insights()
        
        print("\n" + "="*50)
        print("📊 AGENT INSIGHTS")
        print("="*50)
        
        # Memory Statistics
        memory_stats = insights.get("memory_stats", {})
        print(f"\n🧠 MEMORY:")
        print(f"   Total Experiences: {memory_stats.get('total_experiences', 0)}")
        print(f"   Avg Actions/Task: {memory_stats.get('avg_actions_per_task', 0):.1f}")
        
        common_actions = memory_stats.get('common_actions', {})
        if common_actions:
            print(f"   Most Common Actions:")
            for action, count in sorted(common_actions.items(), key=lambda x: x[1], reverse=True)[:5]:
                print(f"     • {action}: {count} times")
        
        # Performance Trends
        trends = insights.get("performance_trends", {})
        print(f"\n📈 PERFORMANCE:")
        success_rate = trends.get("success_rate", 0) * 100
        print(f"   Success Rate: {success_rate:.1f}%")
        print(f"   Total Tasks: {trends.get('total_tasks', 0)}")
        print(f"   Efficiency Trend: {trends.get('efficiency_trend', 'unknown')}")
        
        # Learning Progress
        learning = insights.get("learning_progress", {})
        print(f"\n🎓 LEARNING:")
        print(f"   Templates Generated: {learning.get('templates_generated', 0)}")
        print(f"   Strategy Adaptations: {learning.get('strategy_adaptations', 0)}")
        print(f"   Error Recovery Rate: {learning.get('error_recovery_rate', 0):.1%}")
        
        # Optimization Recommendations
        recommendations = insights.get("optimization_recommendations", [])
        if recommendations:
            print(f"\n🔧 OPTIMIZATION RECOMMENDATIONS:")
            for i, rec in enumerate(recommendations[:5], 1):
                priority = rec.get('priority', 'medium')
                message = rec.get('message', rec.get('suggestion', 'Unknown'))
                print(f"   {i}. [{priority.upper()}] {message}")
        
        print("\n" + "="*50)
        
    except Exception as e:
        print(f"❌ Error getting insights: {e}")

async def show_memory_statistics():
    """Display detailed memory statistics"""
    print("🧠 Analyzing memory...")
    
    if not memory.enabled:
        print("❌ Memory system is disabled (chromadb/sentence-transformers not installed)")
        return
    
    try:
        patterns = memory.get_task_patterns()
        
        print("\n" + "="*50)
        print("🧠 MEMORY STATISTICS")
        print("="*50)
        
        print(f"\n📊 OVERVIEW:")
        print(f"   Total Experiences: {patterns.get('total_experiences', 0)}")
        print(f"   Average Actions per Task: {patterns.get('avg_actions_per_task', 0):.1f}")
        
        # Task Categories
        categories = patterns.get('task_categories', {})
        if categories:
            print(f"\n📂 TASK CATEGORIES:")
            for category, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
                print(f"   • {category}: {count} tasks")
        
        # Common Actions
        common_actions = patterns.get('common_actions', {})
        if common_actions:
            print(f"\n⚡ MOST COMMON ACTIONS:")
            for action, count in sorted(common_actions.items(), key=lambda x: x[1], reverse=True):
                print(f"   • {action}: {count} times")
        
        print("\n" + "="*50)
        
    except Exception as e:
        print(f"❌ Error analyzing memory: {e}")

async def show_performance_analysis():
    """Display detailed performance analysis"""
    print("📈 Analyzing performance...")
    
    try:
        from orchestrator.learning import AdaptiveLearning
        from openai import OpenAI
        
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        adaptive_learning = AdaptiveLearning(client)
        
        # Get performance trends
        trends = adaptive_learning.performance_analyzer.analyze_performance_trends()
        
        print("\n" + "="*50)
        print("📈 PERFORMANCE ANALYSIS")
        print("="*50)
        
        print(f"\n📊 RECENT PERFORMANCE (7 days):")
        print(f"   Total Tasks: {trends.get('total_tasks', 0)}")
        print(f"   Success Rate: {trends.get('success_rate', 0):.1%}")
        print(f"   Avg Actions per Task: {trends.get('avg_actions_per_task', 0):.1f}")
        print(f"   Avg Completion Time: {trends.get('avg_completion_time', 0):.1f}s")
        print(f"   Efficiency Trend: {trends.get('efficiency_trend', 'unknown')}")
        
        # Get optimization opportunities
        opportunities = adaptive_learning.performance_analyzer.identify_optimization_opportunities()
        
        if opportunities:
            print(f"\n🔧 OPTIMIZATION OPPORTUNITIES:")
            for i, opp in enumerate(opportunities[:5], 1):
                opp_type = opp.get('type', 'unknown')
                suggestion = opp.get('suggestion', 'Unknown')
                priority = opp.get('priority', 'medium')
                print(f"   {i}. [{priority.upper()}] {suggestion}")
        
        print("\n" + "="*50)
        
    except Exception as e:
        print(f"❌ Error analyzing performance: {e}")

async def run_improvement_cycle():
    """Run a complete improvement cycle"""
    print("🔧 Running improvement cycle...")
    
    try:
        from openai import OpenAI
        
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        continuous_improvement = ContinuousImprovement(client)
        
        improvement_plan = continuous_improvement.run_improvement_cycle()
        
        print("\n" + "="*50)
        print("🔧 IMPROVEMENT CYCLE RESULTS")
        print("="*50)
        
        # Current Performance
        current_perf = improvement_plan.get("current_performance", {})
        print(f"\n📊 CURRENT PERFORMANCE:")
        print(f"   Success Rate: {current_perf.get('success_rate', 0):.1%}")
        print(f"   Total Tasks: {current_perf.get('total_tasks', 0)}")
        print(f"   Avg Actions: {current_perf.get('avg_actions_per_task', 0):.1f}")
        
        # High Priority Actions
        high_priority = improvement_plan.get("high_priority_actions", [])
        if high_priority:
            print(f"\n🚨 HIGH PRIORITY ACTIONS:")
            for i, action in enumerate(high_priority, 1):
                message = action.get('message', action.get('suggestion', 'Unknown'))
                print(f"   {i}. {message}")
        
        # Medium Priority Actions
        medium_priority = improvement_plan.get("medium_priority_actions", [])
        if medium_priority:
            print(f"\n⚠️  MEDIUM PRIORITY ACTIONS:")
            for i, action in enumerate(medium_priority, 1):
                message = action.get('message', action.get('suggestion', 'Unknown'))
                print(f"   {i}. {message}")
        
        # Estimated Impact
        impact = improvement_plan.get("estimated_impact", {})
        if impact:
            print(f"\n📈 ESTIMATED IMPACT:")
            print(f"   Success Rate Improvement: {impact.get('success_rate_improvement', 0):.1%}")
            print(f"   Efficiency Improvement: {impact.get('efficiency_improvement', 0):.1%}")
            print(f"   Time Savings: {impact.get('time_savings', 0):.1f}s per task")
        
        print("\n" + "="*50)
        
    except Exception as e:
        print(f"❌ Error running improvement cycle: {e}")

def clear_memory():
    """Clear all stored memory"""
    print("🧹 Clearing memory...")
    
    if not memory.enabled:
        print("❌ Memory system is disabled")
        return
    
    try:
        memory.clear_memory()
        print("✅ Memory cleared successfully")
    except Exception as e:
        print(f"❌ Error clearing memory: {e}")

async def test_task_execution():
    """Test task execution with a simple task"""
    print("🎯 Testing task execution...")
    
    test_task = input("Enter test task (or press Enter for default): ").strip()
    if not test_task:
        test_task = "Open https://github.com and take a screenshot"
    
    print(f"Testing: {test_task}")
    
    try:
        from orchestrator.responses_bridge import run_user_task
        
        result = await run_user_task(test_task)
        
        print("\n" + "="*50)
        print("🎯 TEST RESULTS")
        print("="*50)
        
        print(f"Final Message: {result.get('final_message', 'No message')}")
        print(f"Execution Time: {result.get('execution_time', 0):.1f}s")
        print(f"Actions Count: {result.get('actions_count', 0)}")
        print(f"Strategy Used: {result.get('strategy_used', {}).get('strategy', 'unknown')}")
        
        learning_insights = result.get("learning_insights", {})
        if learning_insights:
            print(f"Learning Impact: {learning_insights.get('performance_impact', 'unknown')}")
        
        print("\n" + "="*50)
        
    except Exception as e:
        print(f"❌ Error testing task: {e}")

def show_recent_experiences():
    """Show recent experiences from memory"""
    print("📋 Fetching recent experiences...")
    
    if not memory.enabled:
        print("❌ Memory system is disabled")
        return
    
    try:
        # This would need to be implemented in the memory class
        # For now, we'll show a placeholder
        print("\n" + "="*50)
        print("📋 RECENT EXPERIENCES")
        print("="*50)
        print("Feature not yet implemented in memory class")
        print("="*50)
        
    except Exception as e:
        print(f"❌ Error fetching experiences: {e}")

async def main():
    """Main management interface"""
    print_banner()
    
    while True:
        print_menu()
        choice = input("Enter your choice (1-8): ").strip()
        
        if choice == "1":
            await show_agent_insights()
        elif choice == "2":
            await show_memory_statistics()
        elif choice == "3":
            await show_performance_analysis()
        elif choice == "4":
            await run_improvement_cycle()
        elif choice == "5":
            clear_memory()
        elif choice == "6":
            await test_task_execution()
        elif choice == "7":
            show_recent_experiences()
        elif choice == "8":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1-8.")
        
        input("\nPress Enter to continue...")
        print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    asyncio.run(main())
