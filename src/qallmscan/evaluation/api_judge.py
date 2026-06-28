"""API-backed answer correctness judging utilities."""

from __future__ import annotations

from dataclasses import dataclass
from http.client import HTTPException, RemoteDisconnected
import json
import os
import time
from typing import Any
from urllib import error, request


@dataclass(frozen=True, slots=True)
class ApiJudgeResult:
    """Structured answer correctness judgment returned by an external LLM API."""

    correct: bool
    confidence: float
    reason: str
    matched_reference: str | None
    provider: str
    model: str
    raw_response: str

    def to_dict(self) -> dict[str, Any]:
        """Convert the result into JSON-serializable metadata."""
        return {
            "correct": self.correct,
            "confidence": self.confidence,
            "reason": self.reason,
            "matched_reference": self.matched_reference,
            "provider": self.provider,
            "model": self.model,
            "raw_response": self.raw_response,
        }


class DeepSeekJudgeClient:
    """Minimal DeepSeek chat-completions client for answer judging."""

    def __init__(
        self,
        api_key: str | None = None,
        api_key_env: str = "DEEPSEEK_API_KEY",
        model: str = "deepseek-chat",
        base_url: str = "https://api.deepseek.com",
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        """Create a DeepSeek judge client.

        ``api_key`` may be passed directly, but the recommended usage is to set
        the environment variable named by ``api_key_env``.
        """
        self.api_key = api_key or os.environ.get(api_key_env)
        self.api_key_env = api_key_env
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)

    def judge_answer(
        self,
        question: str,
        answer: str,
        reference_answers: list[str],
    ) -> ApiJudgeResult:
        """Judge one generated answer against reference answers using DeepSeek."""
        if not self.api_key:
            raise RuntimeError(
                f"DeepSeek API key is missing. Set environment variable {self.api_key_env} before running."
            )
        payload = {
            "model": self.model,
            "messages": _build_judge_messages(question=question, answer=answer, reference_answers=reference_answers),
            "temperature": 0,
            "max_tokens": 800,
            "response_format": {"type": "json_object"},
        }
        content = self._post_chat_completion(payload)
        try:
            judgment = _parse_api_judge_content(content)
        except ValueError as exc:
            return ApiJudgeResult(
                correct=False,
                confidence=0.0,
                reason=f"parse_error: {exc}",
                matched_reference=None,
                provider="deepseek",
                model=self.model,
                raw_response=content,
            )
        return ApiJudgeResult(
            correct=judgment["correct"],
            confidence=judgment["confidence"],
            reason=judgment["reason"],
            matched_reference=judgment["matched_reference"],
            provider="deepseek",
            model=self.model,
            raw_response=content,
        )

    def _post_chat_completion(self, payload: dict[str, Any]) -> str:
        """Send one chat completion request and return the response content."""
        endpoint = f"{self.base_url}/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                req = request.Request(endpoint, data=body, headers=headers, method="POST")
                with request.urlopen(req, timeout=self.timeout_seconds) as response:  # noqa: S310 - user-provided API URL.
                    response_payload = json.loads(response.read().decode("utf-8"))
                return str(response_payload["choices"][0]["message"]["content"])
            except error.HTTPError as exc:
                response_body = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"DeepSeek API request failed with HTTP {exc.code}: {response_body}") from exc
            except (
                error.URLError,
                TimeoutError,
                RemoteDisconnected,
                HTTPException,
                ConnectionError,
                KeyError,
                json.JSONDecodeError,
            ) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                break
        raise RuntimeError(f"DeepSeek API request failed: {last_error}") from last_error


def _build_judge_messages(question: str, answer: str, reference_answers: list[str]) -> list[dict[str, str]]:
    """Build a strict JSON-output prompt for answer correctness judging."""
    system = (
        "You are a strict QA answer correctness judge. Use only the provided question and "
        "reference answers. Do not use outside knowledge except to interpret exact semantic "
        "equivalence between the generated answer and references. Return only valid JSON."
    )
    user_payload = {
        "task": "Judge whether generated_answer correctly answers question.",
        "rules": [
            "Return correct=true only if the generated answer is semantically consistent with at least one reference.",
            "Return correct=false for contradiction, wrong entity, wrong number, unsupported uncertainty, or irrelevant answer.",
            "Do not reward answers that merely mention a reference while negating it.",
            "If references are incomplete, be conservative and explain the uncertainty.",
        ],
        "output_schema": {
            "correct": "boolean",
            "confidence": "number between 0 and 1",
            "reason": "short string",
            "matched_reference": "string or null",
        },
        "question": question,
        "generated_answer": answer,
        "reference_answers": reference_answers,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def _parse_api_judge_content(content: str) -> dict[str, Any]:
    """Parse and validate the JSON object returned by the judge model."""
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        payload = json.loads(_extract_json_object(content))
    if not isinstance(payload, dict):
        raise ValueError("API judge response must be a JSON object")
    if "correct" not in payload:
        raise ValueError("API judge response missing required field 'correct'")

    confidence = float(payload.get("confidence", 0.0))
    if confidence < 0.0:
        confidence = 0.0
    if confidence > 1.0:
        confidence = 1.0
    matched_reference = payload.get("matched_reference")
    return {
        "correct": _coerce_bool(payload["correct"]),
        "confidence": confidence,
        "reason": str(payload.get("reason", "")),
        "matched_reference": str(matched_reference) if matched_reference is not None else None,
    }


def _extract_json_object(content: str) -> str:
    """Extract the first JSON object from a model response."""
    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"API judge response did not contain a JSON object: {content}")
    return content[start : end + 1]


def _coerce_bool(value: Any) -> bool:
    """Convert common model-emitted boolean values into a strict bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"API judge field 'correct' must be boolean-like, got {value!r}")
