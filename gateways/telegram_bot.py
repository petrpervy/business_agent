"""
Enhanced Telegram Bot with Memory and Learning Integration
"""
import os, asyncio, sys
from pathlib import Path

# Add parent directory to Python path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from aiogram import Bot, Dispatcher, types
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.client.session.aiohttp import AiohttpSession

from orchestrator.responses_bridge import run_user_task, get_agent_insights
from gateways.approval_state import set_approved, is_approved

# --- ENV ---
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_PROXY = os.getenv("TELEGRAM_PROXY", "").strip()
ALLOWLIST = os.getenv("ALLOWLIST_DOMAINS", "google.com,github.com,cursor.sh")

# Configure aiohttp session with optional proxy (some aiogram builds don't support trust_env)
session = AiohttpSession(proxy=TELEGRAM_PROXY if TELEGRAM_PROXY else None)
bot = Bot(token=TOKEN, session=session)
dp = Dispatcher(storage=MemoryStorage())

# Global memory
conversation_memory = {}

def get_user_context(user_id: int) -> list:
    """Get conversation context for a user"""
    return conversation_memory.get(user_id, [])

def add_to_context(user_id: int, message: str, is_user: bool = True):
    """Add message to user's conversation context"""
    if user_id not in conversation_memory:
        conversation_memory[user_id] = []
    
    role = "user" if is_user else "assistant"
    conversation_memory[user_id].append({
        "role": role,
        "content": message,
        "timestamp": asyncio.get_event_loop().time()
    })
    
    # Keep only last 10 messages to prevent context bloat
    if len(conversation_memory[user_id]) > 10:
        conversation_memory[user_id] = conversation_memory[user_id][-10:]

@dp.message()
async def handle_message(msg: types.Message):
    """Handle all incoming messages"""
    user_id = msg.from_user.id
    
    # Handle commands
    if msg.text == "/start":
        conversation_memory[user_id] = []  # Clear memory on start
        welcome_text = (
            "🤖 **Intelligent Web Assistant**\n\n"
            "I can help you with web tasks using browser automation!\n\n"
            "**Allowed domains:** " + ALLOWLIST + "\n\n"
            "**Commands:**\n"
            "/start - Start fresh\n"
            "/approve - Approve next action\n"
            "/deny - Deny next action\n"
            "/clear - Clear conversation memory\n"
            "/insights - Show agent insights\n\n"
            "**Examples:**\n"
            "• Find pizza places in Rochester NY\n"
            "• Search for Python tutorials on GitHub\n"
            "• Go to Google and search for weather\n\n"
            "Just tell me what you need!"
        )
        await msg.reply(welcome_text, parse_mode=ParseMode.MARKDOWN)
        return
    
    if msg.text == "/approve":
        set_approved(True)
        await msg.reply("✅ Next action approved!")
        return
    
    if msg.text == "/deny":
        set_approved(False)
        await msg.reply("❌ Next action denied!")
        return
    
    if msg.text == "/clear":
        conversation_memory[user_id] = []
        await msg.reply("🧹 Conversation memory cleared.")
        return
    
    if msg.text == "/insights":
        try:
            insights = await get_agent_insights()
            
            insights_text = "📊 *Agent Insights*\n\n"
            
            # Memory stats
            memory_stats = insights.get("memory_stats", {})
            insights_text += f"*Memory:* {memory_stats.get('total_experiences', 0)} experiences\n"
            insights_text += f"*Avg Actions:* {memory_stats.get('avg_actions_per_task', 0):.1f}\n\n"
            
            # Performance trends
            trends = insights.get("performance_trends", {})
            success_rate = trends.get("success_rate", 0) * 100
            insights_text += f"*Success Rate:* {success_rate:.1f}%\n"
            insights_text += f"*Total Tasks:* {trends.get('total_tasks', 0)}\n\n"
            
            # Learning progress
            learning = insights.get("learning_progress", {})
            insights_text += f"*Templates:* {learning.get('templates_generated', 0)}\n"
            insights_text += f"*Adaptations:* {learning.get('strategy_adaptations', 0)}\n"
            
            await msg.reply(insights_text, parse_mode=ParseMode.MARKDOWN)
        except Exception as e:
            await msg.reply(f"❌ Error getting insights: {e}")
        return
    
    # Handle regular text messages
    task = msg.text.strip()
    if not task:
        await msg.reply("Please provide a task to work on!")
        return
    
    # Add user message to context
    add_to_context(user_id, task, is_user=True)
    
    # Get conversation context
    context = get_user_context(user_id)
    
    # Enhance task with context if available
    if len(context) > 1:
        context_text = "\n".join([
            f"{'User' if msg['role'] == 'user' else 'Assistant'}: {msg['content']}" 
            for msg in context[:-1]
        ])
        enhanced_task = (
            f"Conversation context:\n{context_text}\n\n"
            f"Current request: {task}\n\n"
            f"Take browser actions to help with this request. "
            f"Do not just chat - perform actual actions like searching, clicking, filling forms, etc."
        )
    else:
        enhanced_task = (
            f"{task}\n\n"
            f"Take browser actions to help with this request. "
            f"Do not just chat - perform actual actions like searching, clicking, filling forms, etc."
        )
    
    # Send working message
    working_msg = await msg.reply("🤔 Analyzing task and planning strategy...")
    
    try:
        # Execute task with enhanced orchestrator
        result = await asyncio.wait_for(
            run_user_task(enhanced_task, user_id=str(user_id)), 
            timeout=180.0  # 3 minutes timeout
        )
        
        # Update working message with results
        final_message = result.get("final_message", "Task completed.")
        execution_time = result.get("execution_time", 0)
        actions_count = result.get("actions_count", 0)
        strategy_used = result.get("strategy_used", {})
        
        # Build concise response message (no markdown for safety)
        response_text = (
            f"✅ Done\n"
            f"Result: {final_message}\n"
            f"Time: {execution_time:.1f}s • Actions: {actions_count} • Strategy: {strategy_used.get('strategy', 'unknown')}"
        )
        
        # Send screenshot if available
        screenshot_path = result.get("last_screenshot")
        if screenshot_path and os.path.exists(screenshot_path):
            try:
                with open(screenshot_path, 'rb') as photo:
                    await bot.send_photo(
                        chat_id=msg.chat.id,
                        photo=photo,
                        caption="📸 Screenshot of results"
                    )
            except Exception as e:
                print(f"Error sending screenshot: {e}")
        
        # Update working message
        await working_msg.edit_text(response_text)
        
        # Add assistant response to context
        add_to_context(user_id, final_message, is_user=False)
        
    except asyncio.TimeoutError:
        await working_msg.edit_text("⏰ Task timed out after 3 minutes. Please try a simpler task.")
    except Exception as e:
        print(f"Telegram error: {e}")
        await working_msg.edit_text(f"❌ Error: {str(e)}")

async def main():
    """Start the bot"""
    print("🤖 Starting Intelligent Telegram Bot...")
    print(f"📡 Allowed domains: {ALLOWLIST}")
    
    # Resilient start with exponential backoff in case of transient network errors
    delay = 2
    while True:
        try:
            await dp.start_polling(bot)
            break
        except Exception as e:
            print(f"Bot error: {e}")
            print(f"Retrying in {delay}s... (set TELEGRAM_PROXY or check network)")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)

if __name__ == "__main__":
    asyncio.run(main())
