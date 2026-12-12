"""Thin, explicit wrapper over the google-genai SDK used by generation and evaluation.

- Roles, not model names: "gen" (answers), "fast" (in-pipeline verification) and "judge" (eval only:
  question drafting, critique, LLM-as-judge), each with a fallback chain from .env. Keeping the judge a
  different model from the answer model reduces self-preference bias.
- 503/500 -> short backoff retry, then a 3-minute cooldown for that model so later calls go
  straight to the fallback. 429 with a long retryDelay -> that model is skipped for the rest of
  the process. If every model is busy, the whole chain is retried a few rounds.
- On-disk cache keyed by (model, system, prompt, schema, temperature): re-running an ablation
  costs nothing and gives identical outputs.
- Every call records tokens + latency in a UsageLog so the eval can report cost per question.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Literal, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from config import settings

Role = Literal["gen", "fast", "judge"]
T = TypeVar("T", bound=BaseModel)


def _chain(role: Role) -> list[str]:
    primary = {"gen": settings.gemini_gen_model, "fast": settings.gemini_fast_model,
               "judge": settings.gemini_judge_model}[role]
    extra = {"gen": settings.gemini_gen_fallbacks, "fast": settings.gemini_fast_fallbacks,
             "judge": settings.gemini_judge_fallbacks}[role]
    out: list[str] = []
    for m in [primary, *extra.split(",")]:
        if (m := m.strip()) and m not in out:
            out.append(m)
    return out


def _price(model: str) -> tuple[float, float]:
    """USD per 1M (input, output) tokens from GEMINI_PRICES='model=in/out,...'; 0 if not set."""
    for item in settings.gemini_prices.split(","):
        if "=" in item:
            name, p = item.split("=", 1)
            if name.strip() == model:
                i, o = p.split("/")
                return float(i), float(o)
    return 0.0, 0.0


@dataclass
class Call:
    role: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cached: bool

    @property
    def cost_usd(self) -> float:
        pi, po = _price(self.model)
        return (self.input_tokens * pi + self.output_tokens * po) / 1e6


@dataclass
class UsageLog:
    calls: list[Call] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "calls": len(self.calls),
            "cached": sum(c.cached for c in self.calls),
            "input_tokens": sum(c.input_tokens for c in self.calls),
            "output_tokens": sum(c.output_tokens for c in self.calls),
            "cost_usd": round(sum(c.cost_usd for c in self.calls), 6),
            "latency_ms": round(sum(c.latency_ms for c in self.calls), 1),
            "models": sorted({c.model for c in self.calls}),
        }


class _Cache:
    def __init__(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS llm (k TEXT PRIMARY KEY, v TEXT)")
        self.lock = threading.Lock()

    def get(self, k: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT v FROM llm WHERE k = ?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k: str, v: dict) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO llm VALUES (?, ?)", (k, json.dumps(v)))
            self.db.commit()


class QuotaExhausted(RuntimeError):
    """Raised in strict mode when the pinned model is out of quota; callers can stop and resume later."""


class LLM:
    def __init__(self, use_cache: bool = True) -> None:
        self.strict = False   # eval mode: primary model only, never fall back (keeps runs single-model)
        self.client = genai.Client(api_key=settings.gemini_api_key or None)
        self.cache = _Cache(settings.data_dir / "llm_cache.sqlite") if use_cache else None
        self.exhausted: set[str] = set()          # out of quota for this process
        self.cooldown: dict[str, float] = {}      # model -> monotonic time it may be retried

    def generate(
        self,
        role: Role,
        prompt: str,
        system: str | None = None,
        schema: type[T] | None = None,
        temperature: float = 0.1,
        usage: UsageLog | None = None,
    ) -> T | str:
        schema_name = schema.__name__ if schema else ""
        schema_json = json.dumps(schema.model_json_schema(), sort_keys=True) if schema else ""
        last_err: Exception | None = None
        for model in self._candidates(role):
            key = hashlib.sha256(
                json.dumps([model, system, prompt, schema_json, temperature]).encode()
            ).hexdigest()
            if self.cache and (hit := self.cache.get(key)):
                try:
                    parsed = _parse(schema, hit["text"]) if schema else hit["text"]
                except ValueError:
                    parsed = None              # a malformed answer cached by an older version: call again
                if parsed is not None:
                    if usage is not None:
                        # replay the original latency so cached eval runs still report real p95s
                        usage.calls.append(Call(role, model, hit["in"], hit["out"], hit.get("ms", 0.0), True))
                    return parsed
            try:
                for attempt in range(3):       # malformed/truncated JSON (seen with Gemma): ask again
                    text, n_in, n_out, ms = self._call(model, prompt, system, schema, temperature)
                    try:
                        result = _parse(schema, text) if schema else text
                        break
                    except ValueError:
                        if attempt == 2:
                            raise
            except errors.ClientError as e:
                if e.code == 429:
                    delay = _retry_delay(e)
                    if _is_daily(e) or (delay is not None and delay > 300):
                        self.exhausted.add(model)  # daily/zero quota: skip for this process
                    last_err = e
                    continue
                raise
            except errors.ServerError as e:  # still failing after retries -> cool down, try next model
                self.cooldown[model] = time.monotonic() + 180
                last_err = e
                continue
            if self.cache:
                self.cache.put(key, {"text": text, "in": n_in, "out": n_out, "ms": ms, "schema": schema_name})
            if usage is not None:
                usage.calls.append(Call(role, model, n_in, n_out, ms, False))
            return result
        if self.strict and isinstance(last_err, errors.ClientError) and last_err.code == 429 and _is_daily(last_err):
            raise QuotaExhausted(f"{_chain(role)[0]} is out of quota") from last_err
        raise RuntimeError(f"All models for role '{role}' failed: {_chain(role)}") from last_err

    def _candidates(self, role: Role):
        """Models to try, in order: healthy ones first; if all are cooling down, wait and retry rounds.
        Strict (eval) mode has no fallback to switch to, so it waits out overload spikes longer."""
        rounds = 6 if self.strict else 3
        for round_ in range(rounds):
            chain = [m for m in (_chain(role)[:1] if self.strict else _chain(role)) if m not in self.exhausted]
            now = time.monotonic()
            healthy = [m for m in chain if self.cooldown.get(m, 0) <= now]
            yield from healthy
            if not chain:
                return
            if round_ < rounds - 1:
                time.sleep(min(15 * (round_ + 1), 60))
                for m in chain:          # give every non-exhausted model another chance
                    self.cooldown.pop(m, None)

    def _call(self, model, prompt, system, schema, temperature) -> tuple[str, int, int, float]:
        cfg = types.GenerateContentConfig(temperature=temperature, system_instruction=system)
        if schema:
            cfg.response_mime_type = "application/json"
            cfg.response_schema = schema
        for attempt in range(5):
            t0 = time.perf_counter()
            try:
                r = self.client.models.generate_content(model=model, contents=prompt, config=cfg)
            except errors.ServerError:
                if attempt >= 2:
                    raise
                time.sleep(2 * (attempt + 1))
                continue
            except errors.ClientError as e:
                if e.code == 429 and not _is_daily(e) and attempt < 4:
                    # per-minute request/token limit (Gemma sends no retryDelay): wait it out
                    delay = _retry_delay(e)
                    time.sleep((delay if delay is not None and delay <= 300 else 20 * (attempt + 1)) + 1)
                    continue
                raise
            ms = (time.perf_counter() - t0) * 1000
            u = r.usage_metadata
            n_out = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
            return r.text or "", u.prompt_token_count or 0, n_out, ms
        raise RuntimeError("unreachable")


def _parse(schema: type[T], text: str) -> T:
    """Validate JSON output, tolerating what some models wrap around it (```json fences, trailing ```)."""
    try:
        return schema.model_validate_json(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return schema.model_validate_json(text[start:end + 1])


def _is_daily(e: errors.ClientError) -> bool:
    """True for per-day quota 429s (wait for tomorrow); False for per-minute ones (wait a minute)."""
    return "PerDay" in str(e) or "per day" in str(e).lower()


def _retry_delay(e: errors.ClientError) -> float | None:
    details = e.details if isinstance(e.details, dict) else {}
    for d in details.get("error", {}).get("details", []):
        if d.get("retryDelay"):
            m = re.match(r"([\d.]+)s", d["retryDelay"])
            return float(m.group(1)) if m else None
    return None


_llm: LLM | None = None


def get_llm() -> LLM:
    global _llm
    if _llm is None:
        _llm = LLM()
    return _llm
