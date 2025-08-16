# FastAPI + Playwright Operator (HTTP) — v1
import os, json, asyncio, time
from typing import Literal, Dict, Any, Optional
from urllib.parse import urlparse
from pathlib import Path
from dotenv import load_dotenv

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from playwright.async_api import async_playwright, BrowserContext, Page, Error as PWError

# --- ENV ---
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
OP_HOST = os.getenv("OP_HTTP_HOST", "127.0.0.1")
OP_PORT = int(os.getenv("OP_HTTP_PORT", "8766"))  # Changed from 8765 to 8766
PROFILE_DIR = os.getenv("CHROME_PROFILE_DIR", "artifacts/profile")
SCREENS_DIR = Path("artifacts/screens")
ALLOWLIST = [d.strip().lower() for d in os.getenv("ALLOWLIST_DOMAINS", "google.com,github.com,cursor.sh").split(",") if d.strip()]
HEADLESS = os.getenv("BROWSER_HEADLESS", "false").strip().lower() not in ("0", "false", "no")
GUARDS_ENABLED = os.getenv("GUARDS_ENABLED", "false").strip().lower() in ("1", "true", "yes")

SCREENS_DIR.mkdir(parents=True, exist_ok=True)
Path(PROFILE_DIR).mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Local Operator", version="0.1.0")

class OpRequest(BaseModel):
	action: Literal["goto","wait_for","click_selector","fill_selector","press","scroll","screenshot"]
	inputs: Dict[str, Any]
	request_id: str

class OpResponse(BaseModel):
	ok: bool
	result: Optional[Dict[str, Any]] = None
	error: Optional[str] = None
	screenshot_path: Optional[str] = None

# Global browser state
_pw = None
_ctx: Optional[BrowserContext] = None
_page: Optional[Page] = None

def _host_allowed(url: str) -> bool:
	try:
		host = urlparse(url).netloc.split(":")[0].lower()
		return any(host == d or host.endswith(f".{d}") for d in ALLOWLIST)
	except Exception:
		return False

def _shot_path(prefix: str, rid: str) -> Path:
	ts = time.strftime("%Y%m%d_%H%M%S")
	return SCREENS_DIR / f"{ts}_{prefix}_{rid}.png"

async def _ensure_page():
	global _pw, _ctx, _page
	if _pw is None:
		_pw = await async_playwright().start()
	if _ctx is None:
		_ctx = await _pw.chromium.launch_persistent_context(PROFILE_DIR, headless=HEADLESS, args=["--disable-gpu"])
	if _page is None or _page.is_closed():
		pages = _ctx.pages
		_page = pages[0] if pages else await _ctx.new_page()

@app.on_event("startup")
async def _startup():
	await _ensure_page()

@app.on_event("shutdown")
async def _shutdown():
	global _pw, _ctx
	try:
		if _ctx and not _ctx.is_closed():
			await _ctx.close()
		if _pw:
			await _pw.stop()
	except Exception:
		pass

@app.post("/op", response_model=OpResponse)
async def op(req: OpRequest):
	await _ensure_page()
	rid = req.request_id
	try:
		if req.action == "goto":
			url = req.inputs.get("url", "")
			if GUARDS_ENABLED and not _host_allowed(url):
				return OpResponse(ok=False, error=f"Blocked by allow-list: {url}")
			await _page.goto(url, wait_until="domcontentloaded")
			return OpResponse(ok=True, result={"url": _page.url})

		if req.action == "wait_for":
			selector = req.inputs["selector"]
			timeout_ms = int(req.inputs.get("timeout_ms", 5000))
			await _page.wait_for_selector(selector, timeout=timeout_ms, state="visible")
			return OpResponse(ok=True, result={"waited_for": selector})

		if req.action == "click_selector":
			selector = req.inputs["selector"]
			await _page.click(selector, timeout=5000)
			return OpResponse(ok=True, result={"clicked": selector})

		if req.action == "fill_selector":
			selector = req.inputs["selector"]
			text = req.inputs.get("text", "")
			clear = bool(req.inputs.get("clear", True))
			if clear:
				await _page.fill(selector, "", timeout=5000)
			await _page.fill(selector, text, timeout=5000)
			return OpResponse(ok=True, result={"filled": selector, "length": len(text)})

		if req.action == "press":
			key = req.inputs["key"]
			await _page.keyboard.press(key)
			return OpResponse(ok=True, result={"pressed": key})

		if req.action == "scroll":
			dy = int(req.inputs.get("delta_y", 800))
			await _page.evaluate("(dy) => window.scrollBy(0, dy)", dy)
			return OpResponse(ok=True, result={"scrolled": dy})

		if req.action == "screenshot":
			p = _shot_path("shot", rid)
			await _page.screenshot(path=str(p), full_page=True)
			return OpResponse(ok=True, result={"screenshot": str(p)}, screenshot_path=str(p))

		return OpResponse(ok=False, error=f"Unsupported action: {req.action}")

	except PWError as e:
		# Fallback screenshot on error
		p = _shot_path("error", rid)
		try:
			await _page.screenshot(path=str(p), full_page=True)
		except Exception:
			p = None
		return OpResponse(ok=False, error=str(e), screenshot_path=str(p) if p else None)
	except Exception as e:
		# Generic error handling
		return OpResponse(ok=False, error=f"Unexpected error: {str(e)}")

if __name__ == "__main__":
	uvicorn.run(app, host=OP_HOST, port=OP_PORT)
