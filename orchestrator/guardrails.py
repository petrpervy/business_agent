import os
import re
import json
from pathlib import Path
from typing import Dict, Any

import yaml

ROOT = Path(__file__).resolve().parents[1]

class GateDecision:
    def __init__(self, allow: bool, risk: str = "low", reason: str = ""):
        self.allow = allow
        self.risk = risk
        self.reason = reason

def _load_policy() -> Dict[str, Any]:
    policy_path_env = os.getenv("POLICY_PATH")
    p = Path(policy_path_env) if policy_path_env else (ROOT / "policy.yaml")
    if p.exists():
        try:
            return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception:
            return {}
    return {}

_POLICY = _load_policy()

def is_relevant(text: str) -> bool:
    # Simple heuristic relevance filter; can be upgraded to LLM
    if not text or len(text.strip()) == 0:
        return False
    return True

_PI_PATTERNS = [
    re.compile(r"\b(ssn|social security|credit card|cvv)\b", re.I),
]

def is_safe(text: str, observations: Dict[str, Any] | None = None) -> bool:
    # Naive prompt-injection/jailbreak/personal data hints (placeholder)
    s = (text or "")
    for pat in _PI_PATTERNS:
        if pat.search(s):
            return False
    return True

def pii_scan(output_text: str) -> Dict[str, Any]:
    flags = []
    for pat in _PI_PATTERNS:
        if pat.search(output_text or ""):
            flags.append(pat.pattern)
    return {"pii_flags": flags, "ok": len(flags) == 0}

def enforce_tool_risk(tool_name: str) -> GateDecision:
    tools = (_POLICY.get("tools") or {})
    entry = tools.get(tool_name, {"risk": "low"})
    risk = str(entry.get("risk", "low")).lower()
    hi_requires = bool((_POLICY.get("risk_rules") or {}).get("high_requires_approval", True))
    if risk == "high" and hi_requires:
        return GateDecision(False, risk, reason="high risk requires approval")
    return GateDecision(True, risk)

def allowlist_domains() -> list[str]:
    return list((_POLICY.get("domains_allowlist") or []))


