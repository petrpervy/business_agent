# Minimal shared approval flag persisted to file
import json
from pathlib import Path

STATE_FILE = Path(__file__).resolve().parent / "approval_state.json"

def set_approved(flag: bool):
	STATE_FILE.write_text(json.dumps({"approved": bool(flag)}), encoding="utf-8")

def is_approved() -> bool:
	try:
		data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
		return bool(data.get("approved", False))
	except Exception:
		return False
