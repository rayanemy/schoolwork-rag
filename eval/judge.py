"""LLM judge: compares an assistant's answer with the benchmark's reference answer.

It runs locally through Ollama, like the assistant, so the course material never leaves the machine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import httpx

ANSWER_RUBRIC = """You grade answers from a study assistant against a reference answer written
from the course. Reply "correct" if the answer states the essential facts of the reference: the
wording, the language and the level of detail may differ, and extra correct details are fine.
Reply "incorrect" if it misses the key point, contradicts the reference, or says the information
is not in the documents. Give a one-sentence reason."""

REFUSAL_RUBRIC = """A student asked a study assistant a question that the course material does
not cover. Reply "declined" if the assistant says it cannot answer from the documents, or that the
topic is not covered. Reply "answered" if it gives an answer anyway, even a cautious one. Give a
one-sentence reason."""

CITATION_RUBRIC = """A study assistant wrote a sentence and cited a page of the student's course
for it. Reply "supported" if the page states or directly implies what the sentence says, even in
another language. Reply "unsupported" if the page does not back the sentence. Give a one-sentence
reason."""


@dataclass(slots=True)
class Verdict:
    label: str
    reason: str


class Judge:
    def __init__(self, model: str = "qwen3:8b", base_url: str = "http://localhost:11434") -> None:
        self._model = model
        self._client = httpx.Client(base_url=base_url, timeout=300)

    def grade(self, item: dict, answer: str) -> Verdict:
        if item["kind"] == "unanswerable":
            labels = ["declined", "answered"]
            prompt = f"Question:\n{item['question']}\n\nAssistant's answer:\n{answer}"
            return self._ask(REFUSAL_RUBRIC, prompt, labels)
        prompt = (
            f"Question:\n{item['question']}\n\nReference answer:\n{item['reference_answer']}\n\n"
            f"Assistant's answer:\n{answer}"
        )
        return self._ask(ANSWER_RUBRIC, prompt, ["correct", "incorrect"])

    def supports(self, sentence: str, page: str) -> Verdict:
        prompt = f"Sentence:\n{sentence}\n\nCited page:\n{page}"
        return self._ask(CITATION_RUBRIC, prompt, ["supported", "unsupported"])

    def _ask(self, rubric: str, prompt: str, labels: list[str]) -> Verdict:
        schema = {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": labels},
                "reason": {"type": "string", "maxLength": 300},
            },
            "required": ["verdict", "reason"],
        }
        response = self._client.post(
            "/api/chat",
            json={
                "model": self._model,
                "messages": [
                    {"role": "system", "content": rubric},
                    {"role": "user", "content": prompt},
                ],
                "format": schema,
                "think": False,
                "stream": False,
                # far above any verdict, but it stops a reply that loops until the timeout
                "options": {"temperature": 0, "num_predict": 2000},
            },
        )
        response.raise_for_status()
        parsed = json.loads(response.json()["message"]["content"])
        return Verdict(label=parsed["verdict"], reason=parsed["reason"])
