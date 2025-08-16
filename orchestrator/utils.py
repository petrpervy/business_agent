import os, json, time
from pathlib import Path
from urllib.parse import urlparse
import yaml

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
ART_LOGS = ROOT / "artifacts" / "logs"
ART_LOGS.mkdir(parents=True, exist_ok=True)

def load_env():
	env_path = ROOT / ".env"
	if env_path.exists():
		load_dotenv(env_path)

def nowstamp():
	return time.strftime("%Y%m%d_%H%M%S")

def append_jsonl(path: Path, obj: dict):
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("a", encoding="utf-8") as f:
		f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def runlog_path():
	return ART_LOGS / f"{nowstamp()}_run.jsonl"

def parse_allowlist(raw: str):
	return [d.strip().lower() for d in raw.split(",") if d.strip()]

def host_allowed(url: str, allowlist: list[str]) -> bool:
	try:
		host = urlparse(url).netloc.split(":")[0].lower()
		return any(host == d or host.endswith(f".{d}") for d in allowlist)
	except Exception:
		return False

def is_allowed_url(url: str, allowlist: list[str]) -> bool:
	"""Check if URL is allowed (alias for host_allowed)"""
	return host_allowed(url, allowlist)

def load_policy(path: Path | None = None):
	p = path or (ROOT / "policy.yaml")
	if p.exists():
		try:
			return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
		except Exception:
			return {}
	return {}

def risk_for(tool_name: str, policy: dict | None = None) -> str:
	pol = policy if policy is not None else load_policy()
	return str(((pol.get("tools") or {}).get(tool_name, {}) or {}).get("risk", "low")).lower()
