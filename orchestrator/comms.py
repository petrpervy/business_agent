import asyncio
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional

from orchestrator.utils import nowstamp


class AgentComms:
    """Lightweight in-process pub/sub with JSONL persistence per run.

    - publish(topic, message, *, sender=None, recipient=None): writes to JSONL and fan-outs to in-proc queues
    - subscribe(topic): returns an asyncio.Queue you can await from
    - request/response pattern via correlation_id
    """

    def __init__(self, run_id: str, base_dir: Path = Path("artifacts/comms")):
        self.run_id = run_id
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.base_dir / f"{nowstamp()}_{run_id}.jsonl"
        self._topics: Dict[str, asyncio.Queue] = {}

    def _queue_for(self, topic: str) -> asyncio.Queue:
        q = self._topics.get(topic)
        if q is None:
            q = asyncio.Queue()
            self._topics[topic] = q
        return q

    def publish(self, topic: str, message: Dict[str, Any], *, sender: Optional[str] = None, recipient: Optional[str] = None, correlation_id: Optional[str] = None) -> None:
        record = {
            "ts": time.time(),
            "run_id": self.run_id,
            "topic": topic,
            "from": sender,
            "to": recipient,
            "correlation_id": correlation_id,
            "message": message,
        }
        # Persist
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        # Fan-out
        q = self._queue_for(topic)
        try:
            q.put_nowait(record)
        except Exception:
            pass

    def subscribe(self, topic: str) -> asyncio.Queue:
        return self._queue_for(topic)

    async def request(self, topic: str, message: Dict[str, Any], *, timeout: float = 5.0, sender: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """One-shot request/response. Publishes on {topic}.request and waits for {topic}.response with same correlation_id."""
        corr = f"corr_{int(time.time()*1000)}"
        self.publish(f"{topic}.request", message, sender=sender, correlation_id=corr)
        resp_q = self.subscribe(f"{topic}.response")
        end = time.time() + timeout
        while time.time() < end:
            try:
                rec = await asyncio.wait_for(resp_q.get(), timeout=end - time.time())
                if rec.get("correlation_id") == corr:
                    return rec.get("message")
            except asyncio.TimeoutError:
                break
        return None


