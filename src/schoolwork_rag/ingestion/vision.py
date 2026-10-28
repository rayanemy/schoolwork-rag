"""Read page images (scans, image-only slides) with a local vision model.

Each page takes the model 10 to 20 seconds, so its text is cached under the image's hash: indexing
the corpus again only reads the pages that changed.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import httpx

PROMPT = (
    "Transcribe all the text on this course page, keeping its language (French, English or "
    "Russian). Then describe in one or two sentences any table, diagram, chart or picture, so "
    "that the page can be found by its content. Output plain text only."
)


class VisionReader:
    def __init__(self, model: str, base_url: str, cache_path: Path, timeout: float = 600) -> None:
        self._model = model
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self._cache_path = cache_path
        self._cache: dict[str, str] = {}
        self._used_model = False
        if cache_path.exists():
            for line in cache_path.open(encoding="utf-8"):
                entry = json.loads(line)
                self._cache[entry["image"]] = entry["text"]

    def __call__(self, image: bytes) -> str:
        key = f"{self._model}:{hashlib.sha256(image).hexdigest()}"
        if key not in self._cache:
            self._cache[key] = self._read(image)
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self._cache_path.open("a", encoding="utf-8") as cache:
                cache.write(
                    json.dumps({"image": key, "text": self._cache[key]}, ensure_ascii=False) + "\n"
                )
        return self._cache[key]

    def _read(self, image: bytes) -> str:
        self._used_model = True
        response = self._client.post(
            "/api/chat",
            json={
                "model": self._model,
                "messages": [
                    {
                        "role": "user",
                        "content": PROMPT,
                        "images": [base64.b64encode(image).decode()],
                    }
                ],
                "stream": False,
                "think": False,
                # a page never needs more; the cap stops a model that starts repeating itself
                "options": {"temperature": 0, "num_predict": 1500},
            },
        )
        response.raise_for_status()
        return str(response.json()["message"]["content"]).strip()

    def release(self) -> None:
        """Unload the model from the gpu to leave room for the embedder, if it was loaded at all:
        the same call on an unloaded model would load it first."""
        if self._used_model:
            payload = {"model": self._model, "messages": [], "keep_alive": 0}
            self._client.post("/api/chat", json=payload)
