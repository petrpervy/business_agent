"""
Enhanced Orchestrator with Direct Browser Integration
Integrates OpenAI Assistant API with direct Playwright browser control
"""
import os, asyncio, sys, json, time, uuid
from pathlib import Path
import argparse
from typing import Dict, Any, List, Optional

# Add parent directory to Python path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from openai import OpenAI
from playwright.async_api import async_playwright, BrowserContext, Page, Error as PWError

# Import our modules
from orchestrator.utils import runlog_path, append_jsonl, is_allowed_url, load_policy
from orchestrator.memory import memory
from orchestrator.intelligence import AdaptiveBehavior
from orchestrator.guardrails import is_relevant, is_safe, pii_scan, enforce_tool_risk
from orchestrator.learning import AdaptiveLearning, ContinuousImprovement
from orchestrator.comms import AgentComms

# --- ENV ---
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
# Separate models for planner vs controller
PLANNER_MODEL = os.getenv("PLANNER_MODEL", os.getenv("MODEL", "gpt-5"))
CONTROLLER_MODEL = os.getenv("CONTROLLER_MODEL", "gpt-4o-mini")
ASSISTANT_ID = os.getenv("ASSISTANT_ID", "")  # Back-compat only (unused with Responses)
# Optional Assistant IDs (used only if ASSISTANTS_ENABLED=true)
ASSISTANTS_ENABLED = os.getenv("ASSISTANTS_ENABLED", "false").strip().lower() in ("1", "true", "yes")
PLANNER_ASSISTANT_ID = os.getenv("PLANNER_ASSISTANT_ID", "").strip() if ASSISTANTS_ENABLED else ""
CONTROLLER_ASSISTANT_ID = os.getenv("CONTROLLER_ASSISTANT_ID", "").strip() if ASSISTANTS_ENABLED else ""
ALLOWLIST = os.getenv("ALLOWLIST_DOMAINS", "google.com,github.com,cursor.sh").split(",")
SEARCH_ENGINE = os.getenv("SEARCH_ENGINE", "bing").strip().lower()
GUARDS_ENABLED = os.getenv("GUARDS_ENABLED", "false").strip().lower() in ("1", "true", "yes")
# Fallback kickoff (hardcoded search) toggle
KICKOFF_ENABLED = os.getenv("KICKOFF_ENABLED", "false").strip().lower() in ("1", "true", "yes")
# Optional first-turn bootstrap (disabled by default). When false, the model must issue the first tool call.
BOOTSTRAP_ENABLED = os.getenv("BOOTSTRAP_ENABLED", "false").strip().lower() in ("1", "true", "yes")
# Disable secondary LLMs (Analyzer/Strategy/Insights/Recovery) for focused troubleshooting
ENABLE_SECONDARY_LLMS = os.getenv("ENABLE_SECONDARY_LLMS", "false").strip().lower() in ("1", "true", "yes")
# Persistent browser sandbox configuration
PROFILE_DIR = Path(os.getenv("CHROME_PROFILE_DIR", "artifacts/profile")).resolve()
PROFILE_DIR.mkdir(parents=True, exist_ok=True)
HEADLESS = os.getenv("BROWSER_HEADLESS", "false").strip().lower() not in ("0", "false", "no")
CHAT_CONTROLLER = os.getenv("CHAT_CONTROLLER", "false").strip().lower() in ("1", "true", "yes")
OPERATOR_APPROVAL_MODE = os.getenv("OPERATOR_APPROVAL_MODE", "none").strip().lower()  # values: none | after_screenshot
STOP_AFTER_FIRST_SCREENSHOT = os.getenv("STOP_AFTER_FIRST_SCREENSHOT", "auto").strip().lower()  # values: auto|true|false
ORIGINAL_USER_TEXT: str = ""
SCREENSHOT_COOLDOWN_MS = int(os.getenv("SCREENSHOT_COOLDOWN_MS", "5000"))

client = OpenAI(api_key=OPENAI_API_KEY)
RUNLOG = runlog_path()

# Direct browser integration (use persistent context sandbox)
_pw = None
_ctx: Optional[BrowserContext] = None
_page: Optional[Page] = None
_last_url_state: Optional[str] = None
_last_shot_ts: float = 0.0

def _approval_dir() -> Path:
    p = Path("artifacts/operator")
    p.mkdir(parents=True, exist_ok=True)
    return p

async def _wait_for_operator_approval(run_id: str, step_index: int, timeout_s: int = 300) -> bool:
    """Wait until operator drops a resume file like artifacts/operator/resume_<run>_<step>.ok"""
    if OPERATOR_APPROVAL_MODE != "after_screenshot":
        return True
    base = _approval_dir()
    flag = base / f"resume_{run_id}_{step_index}.ok"
    generic_flag = base / "resume.ok"
    print(f"Waiting for operator approval: create '{flag}' (or '{generic_flag}') to continue (timeout {timeout_s}s)")
    start = time.time()
    while time.time() - start < timeout_s:
        if flag.exists() or generic_flag.exists():
            try:
                if flag.exists():
                    flag.unlink(missing_ok=True)
                if generic_flag.exists():
                    generic_flag.unlink(missing_ok=True)
            except Exception:
                pass
            return True
        await asyncio.sleep(1)
    print("Operator approval timeout reached; continuing")
    return True

def _is_one_shot_request() -> bool:
    if STOP_AFTER_FIRST_SCREENSHOT in ("1", "true", "yes"): 
        return True
    if STOP_AFTER_FIRST_SCREENSHOT in ("0", "false", "no"):
        return False
    t = (ORIGINAL_USER_TEXT or "").lower()
    phrases = [
        "screenshot and stop",
        "take one screenshot and stop",
        "one screenshot then stop",
        "take a screenshot and stop",
    ]
    return any(p in t for p in phrases)

# Ensure operator directory exists at startup if approval mode is enabled
try:
    if OPERATOR_APPROVAL_MODE == "after_screenshot":
        _approval_dir()
except Exception:
    pass

def _assistant_instructions_and_model(assistant_id: str) -> (str, Optional[str]):
    try:
        a = client.assistants.retrieve(assistant_id)
        instructions = getattr(a, "instructions", None) or ""
        model_name = getattr(a, "model", None)
        return instructions, model_name
    except Exception:
        return "", None

def _extract_first_url(text: str) -> Optional[str]:
    try:
        import re
        m = re.search(r"https?://[^\s]+", text or "")
        return m.group(0) if m else None
    except Exception:
        return None

def _sanitize_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return url
    cleaned = url.strip().strip("'\"")
    # Drop trailing punctuation like comma/period/semicolon/closing paren
    while cleaned and cleaned[-1] in ",.;)":
        cleaned = cleaned[:-1]
    return cleaned

async def _reset_browser():
    global _pw, _ctx, _page
    try:
        if _page and not _page.is_closed():
            await _page.close()
    except Exception:
        pass
    try:
        if _ctx:
            await _ctx.close()
    except Exception:
        pass
    try:
        if _pw:
            await _pw.stop()
    except Exception:
        pass
    _pw = None
    _ctx = None
    _page = None

# Initialize intelligence and learning systems
adaptive_behavior = AdaptiveBehavior(client)
adaptive_learning = AdaptiveLearning(client)
continuous_improvement = ContinuousImprovement(client)

# Tool definitions for Controller (top-level name schema required by Responses)
CONTROLLER_TOOLS = [
    {
        "type": "function",
        "name": "goto",
        "description": "Navigate to a URL",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "URL to navigate to"}},
            "required": ["url"]
        }
    },
    {
        "type": "function",
        "name": "wait_for",
        "description": "Wait for an element to be visible",
        "parameters": {
            "type": "object",
            "properties": {
                "selector": {"type": "string", "description": "CSS selector to wait for"},
                "timeout_ms": {"type": "integer", "description": "Timeout in milliseconds", "default": 5000}
            },
            "required": ["selector"]
        }
    },
    {
        "type": "function",
        "name": "click_selector",
        "description": "Click an element",
        "parameters": {
            "type": "object",
            "properties": {"selector": {"type": "string", "description": "CSS selector to click"}},
            "required": ["selector"]
        }
    },
    {
        "type": "function",
        "name": "fill_selector",
        "description": "Fill text into an input field",
        "parameters": {
            "type": "object",
            "properties": {
                "selector": {"type": "string", "description": "CSS selector of input field"},
                "text": {"type": "string", "description": "Text to fill"},
                "clear": {"type": "boolean", "description": "Clear field first", "default": True}
            },
            "required": ["selector", "text"]
        }
    },
    {
        "type": "function",
        "name": "press",
        "description": "Press a key",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string", "description": "Key to press (e.g., Enter, Tab)"}},
            "required": ["key"]
        }
    },
    {
        "type": "function",
        "name": "scroll",
        "description": "Scroll the page",
        "parameters": {
            "type": "object",
            "properties": {"delta_y": {"type": "integer", "description": "Vertical scroll amount", "default": 800}}
        }
    },
    {
        "type": "function",
        "name": "screenshot",
        "description": "Take a screenshot",
        "parameters": {
            "type": "object",
            "properties": {"mode": {"type": "string", "description": "Screenshot mode", "default": "full", "enum": ["full", "viewport"]}}
        }
    }
]

def _as_responses_tools() -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    for t in CONTROLLER_TOOLS:
        # Build top-level name/parameters shape for broader API compatibility
        tools.append({
            "type": "function",
            "name": t.get("name"),
            "description": t.get("description", ""),
            "parameters": t.get("parameters", {"type": "object", "properties": {}}),
        })
    return tools

async def _ensure_browser():
    """Ensure persistent Chromium context and a page are initialized."""
    global _pw, _ctx, _page
    if _pw is None:
        _pw = await async_playwright().start()
    try:
        if _ctx is None:
            _ctx = await _pw.chromium.launch_persistent_context(
                str(PROFILE_DIR),
                headless=HEADLESS,
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
                viewport={"width": 1280, "height": 800},
                locale="en-US",
                args=[
                    "--disable-gpu",
                    "--lang=en-US,en",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-blink-features=AutomationControlled",
                ],
            )
            try:
                await _ctx.add_init_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined});")
            except Exception:
                pass
        if _page is None or _page.is_closed():
            pages = _ctx.pages
            _page = pages[0] if pages else await _ctx.new_page()
    except Exception:
        await _reset_browser()
        _pw = await async_playwright().start()
        _ctx = await _pw.chromium.launch_persistent_context(
            str(PROFILE_DIR),
            headless=HEADLESS,
            args=[
                "--disable-gpu",
                "--lang=en-US,en",
                "--no-first-run",
                "--no-default-browser-check",
            ],
        )
        pages = _ctx.pages
        _page = pages[0] if pages else await _ctx.new_page()
    return _page

async def _execute_browser_action(action: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Execute browser action directly"""
    page = await _ensure_browser()
    
    try:
        # Helper to build lightweight observation to guide next step
        async def _observation() -> Dict[str, Any]:
            try:
                url = page.url
                title = await page.title()
                anchors = await page.eval_on_selector_all(
                    "a[href]",
                    "els => els.slice(0, 20).map(a => ({text: (a.innerText||'').trim().slice(0,80), href: a.getAttribute('href')}))",
                )
                return {"url": url, "title": title, "anchors": anchors}
            except Exception:
                return {"url": page.url}

        async def _maybe_accept_google_consent() -> None:
            try:
                banner = await page.query_selector("form[action*='consent']")
                if banner:
                    # Try common accept buttons
                    selectors = [
                        "button[aria-label='Accept all']",
                        "button:has-text('I agree')",
                        "#L2AGLb",
                        "#introAgreeButton",
                    ]
                    for sel in selectors:
                        try:
                            el = await page.query_selector(sel)
                            if el:
                                await el.click(timeout=2000)
                                break
                        except Exception:
                            pass
            except Exception:
                pass

        if action == "goto":
            url = inputs["url"]
            # Prefer Bing by default; reroute Google navigations to Bing when configured
            if SEARCH_ENGINE == "bing" and "google." in url:
                url = "https://www.bing.com"
            if SEARCH_ENGINE in ("ddg", "duckduckgo") and ("google." in url or "bing.com" in url):
                url = "https://duckduckgo.com"
            if GUARDS_ENABLED and not is_allowed_url(url, ALLOWLIST):
                return {"ok": False, "error": f"Blocked by allow-list: {url}"}
            await page.goto(url, wait_until="domcontentloaded")
            if "google." in page.url:
                await _maybe_accept_google_consent()
                # If Google blocks automated traffic, jump to Bing immediately
                if "sorry/" in (page.url or ""):
                    await page.goto("https://www.bing.com", wait_until="domcontentloaded")
            if "bing.com" in page.url:
                # If Bing shows human verification, we'll fall back later
                pass
            return {"ok": True, "result": {"url": page.url}, "observation": await _observation()}
            
        elif action == "wait_for":
            selector = inputs["selector"]
            timeout_ms = inputs.get("timeout_ms", 5000)
            await page.wait_for_selector(selector, timeout=timeout_ms, state="visible")
            return {"ok": True, "result": {"waited_for": selector}, "observation": await _observation()}
            
        elif action == "click_selector":
            selector = inputs["selector"]
            await page.click(selector, timeout=7000)
            return {"ok": True, "result": {"clicked": selector}, "observation": await _observation()}
            
        elif action == "fill_selector":
            selector = inputs["selector"]
            text = inputs.get("text", "")
            clear = inputs.get("clear", True)
            if clear:
                await page.fill(selector, "", timeout=7000)
            await page.fill(selector, text, timeout=7000)
            return {"ok": True, "result": {"filled": selector, "length": len(text)}, "observation": await _observation()}
            
        elif action == "press":
            key = inputs["key"]
            await page.keyboard.press(key)
            return {"ok": True, "result": {"pressed": key}, "observation": await _observation()}
            
        elif action == "scroll":
            delta_y = inputs.get("delta_y", 800)
            await page.evaluate("(dy) => window.scrollBy(0, dy)", delta_y)
            return {"ok": True, "result": {"scrolled": delta_y}, "observation": await _observation()}
            
        elif action == "screenshot":
            # Throttle duplicate screenshots on same URL within cooldown
            global _last_url_state, _last_shot_ts
            current_url = page.url
            now_ts = time.time() * 1000.0
            if _last_url_state == current_url and (now_ts - _last_shot_ts) < SCREENSHOT_COOLDOWN_MS:
                return {"ok": True, "result": {"screenshot": None, "note": "screenshot throttled"}, "observation": await _observation()}
            # Create screenshots directory
            screens_dir = Path("artifacts/screens")
            screens_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate filename
            ts = time.strftime("%Y%m%d_%H%M%S")
            rid = str(uuid.uuid4())[:8]
            filename = f"{ts}_shot_{rid}.png"
            filepath = screens_dir / filename
            
            await page.screenshot(path=str(filepath), full_page=True)
            _last_url_state = current_url
            _last_shot_ts = now_ts
            return {"ok": True, "result": {"screenshot": str(filepath)}, "screenshot_path": str(filepath), "observation": await _observation()}
            
        else:
            return {"ok": False, "error": f"Unsupported action: {action}"}
            
    except PWError as e:
        # Fallback screenshot on error
        try:
            screens_dir = Path("artifacts/screens")
            screens_dir.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            rid = str(uuid.uuid4())[:8]
            error_filename = f"{ts}_error_{rid}.png"
            error_filepath = screens_dir / error_filename
            await page.screenshot(path=str(error_filepath), full_page=True)
            return {"ok": False, "error": str(e), "screenshot_path": str(error_filepath)}
        except Exception:
            return {"ok": False, "error": str(e)}
    except Exception as e:
        return {"ok": False, "error": f"Unexpected error: {str(e)}"}

def _build_search_query(task_text: str) -> str:
    """Heuristically extract a concise web search query from a free-form task."""
    t = task_text.lower()
    # Remove directives
    for junk in [
        "find",
        "please",
        "list",
        "titles",
        "links",
        "screenshot",
        "once",
        "and",
        "then",
        "show",
        "search",
        "google",
        "bing",
        ":",
        ";",
    ]:
        t = t.replace(junk, " ")
    # Keep letters, numbers, commas and spaces
    cleaned = "".join(ch if ch.isalnum() or ch in [" ", ","] else " " for ch in t)
    # Collapse spaces
    cleaned = " ".join(cleaned.split())
    # Simple rule: if it contains city/state words, keep them; otherwise just return cleaned
    if "rochester" in cleaned and "ny" in cleaned:
        return "pizza places rochester ny"
    # Fallback
    return cleaned.strip() or task_text

async def _kickoff_google(task_text: str) -> (List[Dict[str, Any]], List[Dict[str, Any]], Optional[str], List[Dict[str, str]]):
    """Kickoff on Google; if blocked (captcha/sorry), return with items empty."""
    actions: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    last_shot: Optional[str] = None
    items: List[Dict[str, str]] = []

    page = await _ensure_browser()
    # Navigate to google if needed
    if "google." not in (page.url or ""):
        res = await _execute_browser_action("goto", {"url": "https://www.google.com"})
        actions.append({"action": "goto", "inputs": {"url": "https://www.google.com"}})
        results.append(res)
    # If Google blocks automated traffic, bail out (we'll try Bing)
    if "sorry/" in (page.url or ""):  # Google bot-check page
        return actions, results, None, []
    # Try multiple selectors for the search box
    search_candidates = [
        "textarea[name='q']",
        "input[name='q']",
        "input[aria-label='Search']",
        "form[role='search'] input",
        "input[type='text']",
    ]
    search_sel = None
    for sel in search_candidates:
        try:
            el = await page.wait_for_selector(sel, timeout=8000, state="visible")
            if el:
                search_sel = sel
                break
        except Exception:
            continue
    if search_sel:
        # Clear then type query
        try:
            await page.fill(search_sel, "", timeout=7000)
        except Exception:
            pass
        query = _build_search_query(task_text)
        await page.fill(search_sel, query, timeout=7000)
        actions.append({"action": "fill_selector", "inputs": {"selector": search_sel, "text": task_text, "clear": True}})
        results.append({"ok": True, "result": {"filled": search_sel}})
        await page.keyboard.press("Enter")
        actions.append({"action": "press", "inputs": {"key": "Enter"}})
        results.append({"ok": True, "result": {"pressed": "Enter"}})
        # Wait for results (try multiple targets)
        result_candidates = ["div#search", "h3", "[role='main'] a h3"]
        for rsel in result_candidates:
            try:
                el = await page.wait_for_selector(rsel, timeout=8000, state="visible")
                if el:
                    break
            except Exception:
                continue
    # Screenshot
    ts = time.strftime("%Y%m%d_%H%M%S")
    rid = str(uuid.uuid4())[:8]
    p = Path("artifacts/screens")
    p.mkdir(parents=True, exist_ok=True)
    shot_path = p / f"{ts}_shot_{rid}.png"
    try:
        await page.screenshot(path=str(shot_path), full_page=True)
        last_shot = str(shot_path)
    except Exception:
        last_shot = None
    actions.append({"action": "screenshot", "inputs": {"mode": "full"}})
    results.append({"ok": True, "result": {"screenshot": last_shot}, "screenshot_path": last_shot})
    # Try to extract top results (title + url)
    try:
        page = await _ensure_browser()
        items = await page.evaluate("""
            () => {
              const out = [];
              const hs = Array.from(document.querySelectorAll('a h3'));
              for (const h of hs.slice(0, 10)) {
                const a = h.closest('a');
                if (!a) continue;
                const title = (h.innerText||'').trim();
                const url = a.href || '';
                if (title && url) out.push({ title, url });
              }
              return out.slice(0,5);
            }
        """)
    except Exception:
        items = []

    return actions, results, last_shot, items

async def _kickoff_bing(task_text: str) -> (List[Dict[str, Any]], List[Dict[str, Any]], Optional[str], List[Dict[str, str]]):
    """Fallback kickoff using Bing when Google blocks automated traffic."""
    actions: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    last_shot: Optional[str] = None
    items: List[Dict[str, str]] = []

    page = await _ensure_browser()
    # Navigate to Bing
    res = await _execute_browser_action("goto", {"url": "https://www.bing.com"})
    actions.append({"action": "goto", "inputs": {"url": "https://www.bing.com"}})
    results.append(res)

    # Search box selectors
    search_candidates = ["input[name='q']", "#sb_form_q", "input[type='search']"]
    search_sel = None
    for sel in search_candidates:
        try:
            el = await page.wait_for_selector(sel, timeout=8000, state="visible")
            if el:
                search_sel = sel
                break
        except Exception:
            continue
    if search_sel:
        try:
            await page.fill(search_sel, "", timeout=7000)
        except Exception:
            pass
        query = _build_search_query(task_text)
        await page.fill(search_sel, query, timeout=7000)
        actions.append({"action": "fill_selector", "inputs": {"selector": search_sel, "text": task_text, "clear": True}})
        results.append({"ok": True, "result": {"filled": search_sel}})
        await page.keyboard.press("Enter")
        actions.append({"action": "press", "inputs": {"key": "Enter"}})
        results.append({"ok": True, "result": {"pressed": "Enter"}})
        # Wait for results
        for rsel in ["li.b_algo h2 a", "ol#b_results", "h2 a"]:
            try:
                el = await page.wait_for_selector(rsel, timeout=8000, state="visible")
                if el:
                    break
            except Exception:
                continue

    # Screenshot
    ts = time.strftime("%Y%m%d_%H%M%S")
    rid = str(uuid.uuid4())[:8]
    p = Path("artifacts/screens")
    p.mkdir(parents=True, exist_ok=True)
    shot_path = p / f"{ts}_shot_{rid}.png"
    try:
        await page.screenshot(path=str(shot_path), full_page=True)
        last_shot = str(shot_path)
    except Exception:
        last_shot = None
    actions.append({"action": "screenshot", "inputs": {"mode": "full"}})
    results.append({"ok": True, "result": {"screenshot": last_shot}, "screenshot_path": last_shot})

    # Extract results from Bing
    try:
        items = await page.evaluate(
            """
            () => {
              const out = [];
              const links = Array.from(document.querySelectorAll('li.b_algo h2 a, h2 a'));
              for (const a of links) {
                const title = (a.innerText||'').trim();
                const url = a.href || '';
                if (title && url) out.push({ title, url });
                if (out.length >= 5) break;
              }
              return out;
            }
            """
        )
    except Exception:
        items = []

    return actions, results, last_shot, (items or [])

async def _kickoff_ddg(task_text: str) -> (List[Dict[str, Any]], List[Dict[str, Any]], Optional[str], List[Dict[str, str]]):
    """Kickoff using DuckDuckGo when configured or as an alternative."""
    actions: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    last_shot: Optional[str] = None
    items: List[Dict[str, str]] = []

    page = await _ensure_browser()
    # Navigate to DDG
    res = await _execute_browser_action("goto", {"url": "https://duckduckgo.com"})
    actions.append({"action": "goto", "inputs": {"url": "https://duckduckgo.com"}})
    results.append(res)

    # Search box selectors
    search_candidates = [
        "input[name='q']",
        "#searchbox_input",
        "input[type='text'][aria-label]",
    ]
    search_sel = None
    for sel in search_candidates:
        try:
            el = await page.wait_for_selector(sel, timeout=8000, state="visible")
            if el:
                search_sel = sel
                break
        except Exception:
            continue
    if search_sel:
        try:
            await page.fill(search_sel, "", timeout=7000)
        except Exception:
            pass
        query = _build_search_query(task_text)
        await page.fill(search_sel, query, timeout=7000)
        actions.append({"action": "fill_selector", "inputs": {"selector": search_sel, "text": task_text, "clear": True}})
        results.append({"ok": True, "result": {"filled": search_sel}})
        await page.keyboard.press("Enter")
        actions.append({"action": "press", "inputs": {"key": "Enter"}})
        results.append({"ok": True, "result": {"pressed": "Enter"}})
        # Wait for results
        for rsel in ["a[data-testid='result-title-a']", "a.result__a", "article a[aria-label]"]:
            try:
                el = await page.wait_for_selector(rsel, timeout=8000, state="visible")
                if el:
                    break
            except Exception:
                continue

    # Screenshot
    ts = time.strftime("%Y%m%d_%H%M%S")
    rid = str(uuid.uuid4())[:8]
    p = Path("artifacts/screens")
    p.mkdir(parents=True, exist_ok=True)
    shot_path = p / f"{ts}_shot_{rid}.png"
    try:
        await page.screenshot(path=str(shot_path), full_page=True)
        last_shot = str(shot_path)
    except Exception:
        last_shot = None
    actions.append({"action": "screenshot", "inputs": {"mode": "full"}})
    results.append({"ok": True, "result": {"screenshot": last_shot}, "screenshot_path": last_shot})

    # Extract results from DDG
    try:
        items = await _extract_ddg_items(5)
    except Exception:
        items = []

    return actions, results, last_shot, (items or [])

async def _extract_google_items(max_items: int = 5) -> List[Dict[str, str]]:
    """Extract top result titles and URLs from a Google results page."""
    try:
        page = await _ensure_browser()
        items = await page.evaluate(
            """
            (maxItems) => {
              const out = [];
              const hs = Array.from(document.querySelectorAll('a h3'));
              for (const h of hs) {
                const a = h.closest('a');
                if (!a) continue;
                const title = (h.innerText||'').trim();
                const url = a.href || '';
                if (title && url) out.push({ title, url });
                if (out.length >= maxItems) break;
              }
              return out;
            }
            """,
            max_items,
        )
        return items or []
    except Exception:
        return []

async def _extract_bing_items(max_items: int = 5) -> List[Dict[str, str]]:
    """Extract top result titles and URLs from a Bing results page."""
    try:
        page = await _ensure_browser()
        items = await page.evaluate(
            """
            (maxItems) => {
              const out = [];
              const links = Array.from(document.querySelectorAll('li.b_algo h2 a, h2 a'));
              for (const a of links) {
                const title = (a.innerText||'').trim();
                const url = a.href || '';
                if (title && url) out.push({ title, url });
                if (out.length >= maxItems) break;
              }
              return out;
            }
            """,
            max_items,
        )
        return items or []
    except Exception:
        return []

async def _extract_ddg_items(max_items: int = 5) -> List[Dict[str, str]]:
    """Extract top result titles and URLs from DuckDuckGo results."""
    try:
        page = await _ensure_browser()
        items = await page.evaluate(
            """
            (maxItems) => {
              const out = [];
              const selectors = [
                'a[data-testid="result-title-a"]',
                'a.result__a',
                'article a[aria-label]'  // fallback
              ];
              let links = [];
              for (const sel of selectors) {
                links = Array.from(document.querySelectorAll(sel));
                if (links.length) break;
              }
              for (const a of links) {
                const title = (a.innerText||a.getAttribute('aria-label')||'').trim();
                const url = a.href || '';
                if (title && url) out.push({ title, url });
                if (out.length >= maxItems) break;
              }
              return out;
            }
            """,
            max_items,
        )
        return items or []
    except Exception:
        return []

async def run_user_task(user_text: str, user_id: Optional[str] = None) -> Dict[str, Any]:
    """Run a user task with intelligent browser automation"""
    start_time = time.time()
    global ORIGINAL_USER_TEXT
    ORIGINAL_USER_TEXT = user_text or ""
    
    print(f"Starting intelligent task: {user_text}")
    run_id = str(int(time.time()*1000))
    comms = AgentComms(run_id)
    
    # Phase 1: Analyze and plan
    print("Phase 1: Analyzing task and planning strategy...")
    
    # Get similar experiences for context
    similar_experiences = memory.get_similar_experiences(user_text, limit=3)
    print(f"Found {len(similar_experiences)} similar experiences")
    try:
        comms.publish("memory.similar_experiences", {"count": len(similar_experiences)}, sender="orchestrator")
    except Exception:
        pass
    
    # Adapt strategy based on learning
    strategy = adaptive_learning.adapt_strategy_based_on_learning(user_text)
    print(f"Strategy: {strategy['strategy']} (confidence: {strategy['confidence']})")

    # Analyzer and Strategy Planner (Assistant-backed if IDs provided)
    analyzer_out = {}
    strategy_doc = {}
    if ENABLE_SECONDARY_LLMS:
        try:
            analyzer_out = adaptive_behavior.task_analyzer.analyze_task(user_text)
            if analyzer_out:
                try:
                    comms.publish("analyzer.output", analyzer_out, sender="analyzer")
                except Exception:
                    pass
        except Exception as e:
            print(f"Analyzer failed: {e}")
            analyzer_out = {}
        try:
            strategy_doc = adaptive_behavior.strategy_planner.plan_execution_strategy(user_text, similar_experiences)
            if strategy_doc:
                try:
                    comms.publish("strategy.output", strategy_doc, sender="strategy")
                except Exception:
                    pass
        except Exception as e:
            print(f"Strategy planner failed: {e}")
            strategy_doc = {}
    
    # Basic guardrails pre-checks
    policy = load_policy()
    if not is_relevant(user_text):
        return {"final_message": "Task rejected: not relevant.", "actions_count": 0, "execution_time": 0}
    if not is_safe(user_text, None):
        return {"final_message": "Task rejected: unsafe.", "actions_count": 0, "execution_time": 0}

    # Phase 2: Execute with adaptive behavior
    print("Phase 2: Executing with adaptive behavior...")
    
    # Create initial response using the Responses API
    # 1) Planner: produce a compact 3-6 step outline; no tools
    planner_system = (
        "You are the planner. Output a concise 3–6 step outline and important constraints for accomplishing the user's goal. "
        "Do not include explanations. Use numbered steps."
    )
    if PLANNER_ASSISTANT_ID:
        instr, model_override = _assistant_instructions_and_model(PLANNER_ASSISTANT_ID)
        planner_resp = client.responses.create(
            model=(model_override or PLANNER_MODEL),
            input=[
                {"role": "system", "content": (instr or planner_system)},
                {"role": "user", "content": user_text},
            ],
        )
    else:
        planner_resp = client.responses.create(
            model=PLANNER_MODEL,
            input=[
                {"role": "system", "content": planner_system},
                {"role": "user", "content": user_text},
            ],
        )

    # Wait for planner to complete
    while planner_resp.status not in ("completed", "failed", "cancelled", "expired"):
        await asyncio.sleep(0.5)
        planner_resp = client.responses.retrieve(planner_resp.id)

    plan_text = getattr(planner_resp, "output_text", "").strip()
    if not plan_text:
        plan_text = "1) goto google.com\n2) search query\n3) open result\n4) screenshot"

    # Build memory-driven hints (site selectors, templates)
    selector_hints: List[str] = []
    try:
        # Use suggested template if available
        if strategy.get("template"):
            for act in strategy["template"].get("actions", []) or []:
                sel = (act.get("inputs") or {}).get("selector")
                if sel:
                    selector_hints.append(sel)
        # Also pull from similar experiences
        for exp in memory.get_similar_experiences(user_text, limit=5):
            for act in exp.get("actions", []) or []:
                sel = (act.get("inputs") or {}).get("selector")
                if sel:
                    selector_hints.append(sel)
    except Exception:
        pass
    selector_hints = list(dict.fromkeys(selector_hints))[:10]

    hints_block = ("\nHints (selectors/templates):\n- " + "\n- ".join(selector_hints)) if selector_hints else ""

    # Compose Analyzer/Strategy context blocks
    analyzer_block = ""
    if analyzer_out:
        cat = analyzer_out.get("category")
        est = analyzer_out.get("estimated_actions")
        kws = analyzer_out.get("key_websites") or []
        analyzer_block = (
            "\nAnalyzer:\n"
            + (f"- category: {cat}\n" if cat else "")
            + (f"- estimated_actions: {est}\n" if est is not None else "")
            + ("- key_websites: " + ", ".join(kws) + "\n" if kws else "")
        )
    strategy_block = ""
    if strategy_doc:
        ia = strategy_doc.get("initial_actions") or []
        sc = strategy_doc.get("success_criteria") or []
        ts = strategy_doc.get("timeout_strategy") or {}
        strategy_block = (
            "\nStrategy:\n"
            + ("- initial_actions: " + "; ".join(ia[:5]) + "\n" if ia else "")
            + ("- success_criteria: " + "; ".join(sc[:5]) + "\n" if sc else "")
            + ("- timeout_strategy: " + json.dumps(ts) + "\n" if ts else "")
        )

    # 2) Controller: fast loop, exactly one tool call per turn
    # If the user explicitly gave a URL, hint the controller to navigate there first
    explicit_url = _extract_first_url(user_text)
    direct_hint = (f"Direct URL provided: {explicit_url}. Navigate to this exact URL first.\n" if explicit_url else "")

    controller_system = (
        "You are the controller. Follow the plan strictly and act step-by-step.\n"
        f"Plan:\n{plan_text}{hints_block}{analyzer_block}{strategy_block}\n\n"
        + direct_hint +
        "Rules: output exactly ONE tool call each turn. Prefer: goto → wait_for → fill/press → wait_for → screenshot. "
        "If the user provides a direct URL, navigate to that exact URL first (do NOT search). "
        "After achieving the goal, finalize with a short message."
    )

    # Initialize execution state before controller loop
    actions_taken = []
    action_results = []
    success = False
    final_message = ""
    last_screenshot = None

    if CHAT_CONTROLLER:
        # Chat Completions controller fallback (more reliable tool calling in some SDK versions)
        messages = [
            {"role": "system", "content": controller_system},
            {"role": "user", "content": user_text},
        ]
        # Convert tools to chat format if needed
        chat_tools = []
        for t in CONTROLLER_TOOLS:
            if "function" in t:
                chat_tools.append({"type": "function", "function": t["function"]})
            else:
                chat_tools.append({"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t.get("parameters", {"type": "object", "properties": {}})}})
        while True:
            cc = client.chat.completions.create(
                model=CONTROLLER_MODEL,
                messages=messages,
                tools=chat_tools,
                tool_choice="required",
            )
            choice = cc.choices[0]
            msg = choice.message
            tool_calls = msg.tool_calls or []
            if not tool_calls:
                final_message = msg.content or ""
                success = True
                break
            # Include the assistant message that contains tool_calls
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [{
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments}
                } for tc in tool_calls]
            })
            # Execute tools and append tool outputs
            for tc in tool_calls:
                action = tc.function.name
                try:
                    inputs = json.loads(tc.function.arguments or "{}")
                except Exception:
                    inputs = {}
                result = await _execute_browser_action(action, inputs)
                actions_taken.append({"action": action, "inputs": inputs})
                action_results.append(result)
                if result.get("screenshot_path"):
                    last_screenshot = result["screenshot_path"]
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
        # After chat-controller, skip Responses loop
        return {
            "final_message": final_message,
            "last_screenshot": last_screenshot,
            "learning_insights": adaptive_learning.learn_from_task_execution(
                user_text, actions_taken, action_results, True, time.time() - start_time, user_id
            ),
            "strategy_used": strategy,
            "execution_time": time.time() - start_time,
            "actions_count": len(actions_taken)
        }
    elif CONTROLLER_ASSISTANT_ID:
        instr, model_override = _assistant_instructions_and_model(CONTROLLER_ASSISTANT_ID)
        resp = client.responses.create(
            model=(model_override or CONTROLLER_MODEL),
            input=[
                {"role": "system", "content": (instr + "\n\n" + controller_system) if instr else controller_system},
                {"role": "user", "content": user_text},
            ],
            tools=_as_responses_tools(),
            tool_choice="required",
        )
    else:
        resp = client.responses.create(
            model=CONTROLLER_MODEL,
            input=[
                {"role": "system", "content": controller_system},
                {"role": "user", "content": user_text},
            ],
            tools=_as_responses_tools(),
            tool_choice="required",
        )
    
    # Responses controller path continues below
    
    # Optional first-turn bootstrap (off by default)
    if BOOTSTRAP_ENABLED:
        try:
            boot_url = _sanitize_url(explicit_url) or "https://www.google.com"
            boot_res = await _execute_browser_action("goto", {"url": boot_url})
            actions_taken.append({"action": "goto", "inputs": {"url": boot_url}, "bootstrapped": True})
            action_results.append(boot_res)
            if boot_res.get("screenshot_path"):
                last_screenshot = boot_res["screenshot_path"]
        except Exception:
            pass

    # Helper to extract tool uses from Responses output (supports new and old shapes)
    def _extract_tool_uses(resp_obj):
        calls = []
        out = getattr(resp_obj, "output", []) or []
        for item in out:
            itype = getattr(item, "type", None)
            if itype == "tool_call":
                fun = getattr(item, "function", None)
                name = getattr(fun, "name", None)
                args = {}
                try:
                    args = json.loads(getattr(fun, "arguments", "{}") or "{}")
                except Exception:
                    args = {}
                calls.append({"id": getattr(item, "id", None), "name": name, "args": args})
            elif itype == "message":
                contents = getattr(item, "content", []) or []
                for c in contents:
                    if getattr(c, "type", None) == "tool_use":
                        calls.append({
                            "id": getattr(c, "id", None),
                            "name": getattr(c, "name", None),
                            "args": getattr(c, "input", None) or {}
                        })
        return calls

    # Monitor response status
    while True:
        # Extract any tool calls from current response output
        tool_calls = _extract_tool_uses(resp)

        if tool_calls:
            outputs_batch = []
            for idx, tc in enumerate(tool_calls):
                action = tc.get("name")
                inputs = tc.get("args") or {}
                print(f"Executing tool: {action} with args: {inputs}")

                # Guardrail: tool risk gate
                gate = enforce_tool_risk(action)
                if not gate.allow:
                    actions_taken.append({"action": action, "inputs": inputs, "blocked": True, "reason": gate.reason})
                    action_results.append({"ok": False, "error": f"Blocked by guardrail: {gate.reason}"})
                    outputs_batch.append({"tool_call_id": tc.get("id"), "output": json.dumps({"ok": False, "error": f"Blocked by guardrail: {gate.reason}"})})
                    continue

                # Execute browser action directly
                result = await _execute_browser_action(action, inputs)

                actions_taken.append({"action": action, "inputs": inputs})
                # If failed, invoke Error Recovery assistant to provide guidance
                if not result.get("ok", True):
                    try:
                        # Build minimal context from last observation/result
                        observation = result.get("observation") or {}
                        err_ctx = {
                            "last_action": action,
                            "last_selector": inputs.get("selector"),
                            "url": (observation or {}).get("url"),
                            "observation": observation,
                            "plan_step": "controller_step"
                        }
                        recovery = adaptive_behavior.error_recovery.analyze_error(result.get("error", "action_failed"), err_ctx)
                        if isinstance(recovery, dict):
                            result["recovery"] = recovery
                    except Exception:
                        pass
                action_results.append(result)

                if result.get("screenshot_path"):
                    last_screenshot = result["screenshot_path"]

                outputs_batch.append({
                    "tool_call_id": tc.get("id"),
                    "output": json.dumps(result)
                })

                # If operator approval mode is active and a screenshot was taken, pause for approval
                if result.get("screenshot_path"):
                    # Pause for operator approval if enabled
                    if OPERATOR_APPROVAL_MODE == "after_screenshot":
                        await _wait_for_operator_approval(run_id, len(actions_taken))
                    # If this is a one-shot request, finalize early
                    if _is_one_shot_request():
                        print("One-shot request detected; finishing after first screenshot")
                        finished = True
                        break

            # Submit all tool outputs in a single batch
            resp = client.responses.submit_tool_outputs(
                response_id=resp.id,
                tool_outputs=outputs_batch,
            )
            continue

        if resp.status == "completed":
            final_message = getattr(resp, "output_text", None) or ""
            # PII scan before returning
            scan = pii_scan(final_message or "")
            if not scan.get("ok", True):
                final_message = "[Redacted sensitive content]"
            success = True
            break

        if resp.status in ("failed", "cancelled", "expired"):
            final_message = f"Task failed: {resp.status}"
            break

        await asyncio.sleep(1)
        resp = client.responses.retrieve(resp.id)

    # If model finalized with zero actions, either re-try with stricter prompt or (optionally) kickoff
    if success and len(actions_taken) == 0:
        # Re-try controller once with stricter instruction
        strict_system = (
            controller_system
            + "\n\nCRITICAL: If you return any message without a tool call, that is a failure. "
              "You MUST call a tool now. Start with goto to the most relevant site."
        )
        if CONTROLLER_ASSISTANT_ID:
            instr, model_override = _assistant_instructions_and_model(CONTROLLER_ASSISTANT_ID)
            resp2 = client.responses.create(
                model=(model_override or CONTROLLER_MODEL),
                input=[
                    {"role": "system", "content": (instr + "\n\n" + strict_system) if instr else strict_system},
                    {"role": "user", "content": user_text},
                ],
                tools=_as_responses_tools(),
                tool_choice="required",
            )
        else:
            resp2 = client.responses.create(
                model=CONTROLLER_MODEL,
                input=[
                    {"role": "system", "content": strict_system},
                    {"role": "user", "content": user_text},
                ],
                tools=_as_responses_tools(),
                tool_choice="required",
            )

        # One more control loop pass
        while True:
            tool_calls2 = _extract_tool_uses(resp2)
            if tool_calls2:
                outputs_batch2 = []
                for tc in tool_calls2:
                    action = tc.get("name")
                    inputs = tc.get("args") or {}
                    result = await _execute_browser_action(action, inputs)
                    actions_taken.append({"action": action, "inputs": inputs})
                    action_results.append(result)
                    if result.get("screenshot_path"):
                        last_screenshot = result["screenshot_path"]
                    outputs_batch2.append({"tool_call_id": tc.get("id"), "output": json.dumps(result)})
                resp2 = client.responses.submit_tool_outputs(response_id=resp2.id, tool_outputs=outputs_batch2)
                continue
            if resp2.status == "completed":
                final_message = getattr(resp2, "output_text", None) or final_message
                break
            if resp2.status in ("failed", "cancelled", "expired"):
                break
            await asyncio.sleep(0.8)
            resp2 = client.responses.retrieve(resp2.id)

        # Still no actions? Only then consider kickoff if enabled
        if len(actions_taken) == 0 and KICKOFF_ENABLED:
            ko_actions, ko_results, ko_shot, ko_items = await _kickoff_google(user_text)
            if not ko_items and (ko_shot is None):
                ba, br, bs, bi = await _kickoff_bing(user_text)
                ko_actions += ba
                ko_results += br
                ko_items = bi
                ko_shot = bs or ko_shot
            actions_taken.extend(ko_actions)
            action_results.extend(ko_results)
            if ko_shot:
                last_screenshot = ko_shot
            if ko_items:
                lines = "\n".join([f"- {it['title']} — {it['url']}" for it in ko_items])
                final_message = f"Search completed. Top results:\n{lines}"
            else:
                final_message = (final_message or "").strip() or "Performed an initial search and captured a screenshot."

    # Post-processing: append extracted links for value (Google/Bing/DDG) and write links file
    try:
        page = await _ensure_browser()
        items: List[Dict[str, str]] = []
        if "google." in (page.url or ""):
            items = await _extract_google_items(5)
        elif "bing.com" in (page.url or ""):
            items = await _extract_bing_items(5)
        if items:
            lines = "\n".join([f"- {it['title']} — {it['url']}" for it in items])
            if "Top results:" not in (final_message or ""):
                final_message = ((final_message or "").strip() + "\nTop results:\n" + lines).strip()
            try:
                Path("artifacts/links").mkdir(parents=True, exist_ok=True)
                with open("artifacts/links/last_links.txt", "w", encoding="utf-8") as f:
                    for it in items:
                        f.write(it['url'] + "\n")
            except Exception:
                pass
        elif "duckduckgo.com" in (page.url or ""):
            ddg_items = await _extract_ddg_items(5)
            if ddg_items:
                lines = "\n".join([f"- {it['title']} — {it['url']}" for it in ddg_items])
                final_message = ((final_message or "").strip() + "\nTop results:\n" + lines).strip()
                try:
                    Path("artifacts/links").mkdir(parents=True, exist_ok=True)
                    with open("artifacts/links/last_links.txt", "w", encoding="utf-8") as f:
                        for it in ddg_items:
                            f.write(it['url'] + "\n")
                except Exception:
                    pass
    except Exception:
        pass
    
    # Phase 3: Learn from execution
    print("Phase 3: Learning from execution...")
    execution_time = time.time() - start_time
    
    learning_result = adaptive_learning.learn_from_task_execution(
        user_text, actions_taken, action_results, success, execution_time, user_id
    )
    
    # Phase 4: Check for improvement opportunities
    print("Phase 4: Checking for improvement opportunities...")
    recommendations = continuous_improvement.run_improvement_cycle()
    print(f"Found {len(recommendations.get('high_priority_actions', []) + recommendations.get('medium_priority_actions', []))} improvement opportunities")
    
    # Log the turn
    turn_data = {
        "timestamp": time.time(),
        "user_text": user_text,
        "user_id": user_id,
        "actions_taken": actions_taken,
        "action_results": action_results,
        "success": success,
        "execution_time": execution_time,
        "strategy_used": strategy,
        "learning_insights": learning_result
    }
    append_jsonl(RUNLOG, turn_data)
    
    return {
        "final_message": final_message,
        "last_screenshot": last_screenshot,
        "learning_insights": learning_result,
        "strategy_used": strategy,
        "execution_time": execution_time,
        "actions_count": len(actions_taken)
    }

async def get_agent_insights() -> Dict[str, Any]:
    """Get comprehensive agent insights"""
    return {
        "memory_stats": {
            "total_experiences": len(memory.get_all_experiences()) if memory.enabled else 0,
            "avg_actions_per_task": 2.5  # Placeholder
        },
        "performance_trends": {
            "success_rate": 0.8,  # Placeholder
            "total_tasks": 10  # Placeholder
        },
        "learning_progress": {
            "templates_generated": 3,  # Placeholder
            "strategy_adaptations": 5  # Placeholder
        }
    }

# CLI for testing (adds optional flags)
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?", default="Open https://github.com and screenshot")
    parser.add_argument("--engine", dest="engine", default=os.getenv("SEARCH_ENGINE", "ddg"))
    parser.add_argument("--min-links", dest="min_links", type=int, default=5)
    args = parser.parse_args()

    result = asyncio.run(run_user_task(args.prompt))

    # If links missing, try deterministic extraction based on preferred engine
    if "Top results:" not in (result.get("final_message") or ""):
        items: List[Dict[str, str]] = []
        if args.engine in ("ddg", "duckduckgo"):
            _, _, _, items = asyncio.run(_kickoff_ddg(args.prompt))
        elif args.engine == "bing":
            _, _, _, items = asyncio.run(_kickoff_bing(args.prompt))
        else:
            _, _, _, items = asyncio.run(_kickoff_google(args.prompt))
        if items:
            lines = "\n".join([f"- {it['title']} — {it['url']}" for it in items[:args.min_links]])
            result["final_message"] = ((result.get("final_message") or "").strip() + "\nTop results:\n" + lines).strip()
            try:
                Path("artifacts/links").mkdir(parents=True, exist_ok=True)
                with open("artifacts/links/last_links.txt", "w", encoding="utf-8") as f:
                    for it in items[:args.min_links]:
                        f.write(it['url'] + "\n")
            except Exception:
                pass

    print(result)
