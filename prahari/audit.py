"""Hash-chained audit log (JSON Lines).

Each entry stores the hash of the previous entry, so editing or deleting any past
line breaks the chain and `verify` reports where.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


def _digest(entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _last(self) -> tuple[int, str]:
        if not self.path.exists():
            return 0, GENESIS
        last = None
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last = line
        if last is None:
            return 0, GENESIS
        e = json.loads(last)
        return int(e["seq"]), e["hash"]

    def append(self, actor: str, action: str, payload: dict | None = None) -> dict:
        seq, prev = self._last()
        entry = {
            "seq": seq + 1,
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "actor": actor,
            "action": action,
            "payload": payload or {},
            "prev_hash": prev,
        }
        entry["hash"] = _digest(entry)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        return entry

    def verify(self) -> tuple[bool, str]:
        if not self.path.exists():
            return True, "log is empty"
        prev, expected_seq, n = GENESIS, 1, 0
        with self.path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                e = json.loads(line)
                if e.get("seq") != expected_seq:
                    return False, f"line {lineno}: sequence {e.get('seq')} but expected {expected_seq}"
                if e.get("prev_hash") != prev:
                    return False, f"line {lineno}: previous-hash link is broken"
                if _digest(e) != e.get("hash"):
                    return False, f"line {lineno}: entry content does not match its hash"
                prev, expected_seq, n = e["hash"], expected_seq + 1, n + 1
        return True, f"{n} entries verified"
