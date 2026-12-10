"""Model replies saved on disk, keyed by exactly what was asked.

Two uses. In live mode it is a cache: an identical request is answered from disk at no
cost, which protects rate limits and makes evaluation runs repeatable. In replay mode it is
the only source of replies: no key and no network, so a reviewer can rerun the recorded
runs and get the same LLM decisions.

One JSON file per reply, named by a hash of provider, model and request. Writes go to a
temporary file first, so a crash never leaves a half-written recording.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hiresense.llm.chat_model_client import ChatCompletion, ChatRequest, CompletionStop


class RecordedResponses:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def key(self, provider: str, model: str, request: ChatRequest) -> str:
        material = f"{provider}\n{model}\n{request.fingerprint()}".encode()
        return hashlib.sha256(material).hexdigest()

    def get(self, key: str) -> ChatCompletion | None:
        path = self._path(key)
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return ChatCompletion(
            text=data["text"],
            tokens_in=int(data["tokens_in"]),
            tokens_out=int(data["tokens_out"]),
            stop=CompletionStop(data["stop"]),
        )

    def put(self, key: str, completion: ChatCompletion, *, provider: str, model: str) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "provider": provider,
            "model": model,
            "text": completion.text,
            "tokens_in": completion.tokens_in,
            "tokens_out": completion.tokens_out,
            "stop": completion.stop.value,
        }
        partial = path.with_name(path.name + ".partial")
        partial.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        partial.replace(path)

    def _path(self, key: str) -> Path:
        return self._directory / key[:2] / f"{key}.json"
