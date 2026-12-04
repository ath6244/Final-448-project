"""Async OpenAI-compatible client with SQLite cache, retries, concurrency limit, spend cap, mock mode."""
import asyncio
import hashlib
import json
import random
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from .config import CACHE_DIR, LABELS, PRICES


class SpendCapExceeded(RuntimeError):
    pass


class CacheMiss(RuntimeError):
    """Raised in offline mode when a call is not in the cache."""


@dataclass
class RawResult:
    text: str
    in_tok: int
    out_tok: int
    latency: float
    cached: bool
    cost: float


def cache_key(model: str, messages: list, temperature: float, sample_index: int) -> str:
    payload = json.dumps([model, messages, float(temperature), int(sample_index)],
                         sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Cache:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, model TEXT, agent TEXT, "
            "temperature REAL, sample_index INTEGER, messages TEXT, response TEXT, in_tok INTEGER, "
            "out_tok INTEGER, latency REAL, cost REAL, created TEXT)")
        self.conn.commit()

    def get(self, key):
        return self.conn.execute(
            "SELECT response, in_tok, out_tok, latency, cost FROM calls WHERE key=?", (key,)).fetchone()

    def put(self, key, model, agent, temperature, sample_index, messages, r: RawResult):
        self.conn.execute(
            "INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (key, model, agent, temperature, sample_index, json.dumps(messages, ensure_ascii=False),
             r.text, r.in_tok, r.out_tok, r.latency, r.cost, datetime.now(timezone.utc).isoformat()))
        self.conn.commit()

    def total_spend(self, model=None):
        q, a = "SELECT COALESCE(SUM(cost),0), COUNT(*) FROM calls", ()
        if model:
            q, a = q + " WHERE model=?", (model,)
        return self.conn.execute(q, a).fetchone()


class LLMClient:
    def __init__(self, model="gpt-4o-mini", base_url=None, concurrency=8, max_usd=15.0,
                 price_in=None, price_out=None, dry_run=False, cache_path=None, max_retries=6,
                 offline=False):
        self.dry_run = dry_run
        self.offline = offline
        self.model = "mock" if dry_run else model
        pin, pout = PRICES.get(self.model, (None, None))
        self.price_in = price_in if price_in is not None else pin
        self.price_out = price_out if price_out is not None else pout
        if self.price_in is None or self.price_out is None:
            raise ValueError(f"No price for model {self.model}; pass --price-in/--price-out")
        self.max_usd = max_usd
        self.max_retries = max_retries
        self.sem = asyncio.Semaphore(concurrency)
        default_cache = CACHE_DIR / ("mock.sqlite" if dry_run else "llm_cache.sqlite")
        self.cache = Cache(cache_path or default_cache)
        self.spent = 0.0  # fresh (non-cached) spend in this process
        self.n_fresh = 0
        self.n_cached = 0
        self._client = None
        if not dry_run:
            import os
            from dotenv import load_dotenv
            from openai import AsyncOpenAI
            load_dotenv()
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("OPENAI_API_KEY not set (put it in .env)")
            self._client = AsyncOpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=90)

    def cost(self, in_tok, out_tok):
        return (in_tok * self.price_in + out_tok * self.price_out) / 1e6

    async def chat(self, messages, temperature, sample_index=0, agent="") -> RawResult:
        key = cache_key(self.model, messages, temperature, sample_index)
        hit = self.cache.get(key)
        if hit is not None:
            self.n_cached += 1
            text, i, o, lat, _ = hit
            return RawResult(text, i, o, lat, True, self.cost(i, o))
        if self.offline:
            raise CacheMiss(f"offline mode: {agent} call not in cache")
        if self.spent >= self.max_usd:
            raise SpendCapExceeded(f"Spend cap ${self.max_usd:.2f} reached (spent ${self.spent:.4f})")
        async with self.sem:
            if self.dry_run:
                text, i, o, lat = _mock_call(key, agent, messages)
            else:
                text, i, o, lat = await self._call_api(messages, temperature)
        r = RawResult(text, i, o, lat, False, self.cost(i, o))
        self.spent += r.cost
        self.n_fresh += 1
        self.cache.put(key, self.model, agent, temperature, sample_index, messages, r)
        if self.spent > self.max_usd:
            raise SpendCapExceeded(f"Spend cap ${self.max_usd:.2f} exceeded (spent ${self.spent:.4f})")
        return r

    async def _call_api(self, messages, temperature):
        from openai import (APIConnectionError, APIStatusError, APITimeoutError,
                            RateLimitError)
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = await self._client.chat.completions.create(
                    model=self.model, messages=messages, temperature=temperature,
                    response_format={"type": "json_object"})
                lat = time.perf_counter() - t0
                u = resp.usage
                return (resp.choices[0].message.content or "", u.prompt_tokens,
                        u.completion_tokens, lat)
            except (RateLimitError, APIConnectionError, APITimeoutError, APIStatusError) as e:
                status = getattr(e, "status_code", None)
                retryable = isinstance(e, (RateLimitError, APIConnectionError, APITimeoutError)) \
                    or (status is not None and status >= 500)
                if not retryable or attempt == self.max_retries:
                    raise
                await asyncio.sleep(min(60.0, 2 ** attempt + random.random()))


# ---------------------------------------------------------------- mock backend
def _mock_call(key, agent, messages):
    rng = random.Random(key)
    prompt_chars = sum(len(m["content"]) for m in messages)
    if rng.random() < 0.03:
        text = "{not valid json"
    else:
        text = json.dumps(_mock_payload(agent, rng))
    return text, max(1, prompt_chars // 4), max(1, len(text) // 4), rng.uniform(0.3, 2.0)


def _mock_payload(agent, rng):
    p = round(rng.random(), 2)
    conf = rng.choice(["low", "medium", "high", "high"])
    words = " ".join(rng.choice(["claim", "data", "record", "budget", "vote", "tax"]) for _ in range(40))
    if agent == "claim_analyzer":
        return {"core_claim": words[:80], "sub_claims": ["a", "b"], "vague_wording": ["c"],
                "evidence_needed": ["d"]}
    if agent in ("prosecutor", "defender"):
        return {"argument": words, "key_points": ["x", "y"], "p_true": p, "confidence": conf}
    if agent.startswith("rebuttal"):
        return {"rebuttal": words, "p_true": p, "confidence": conf}
    if agent == "context_analyst":
        w = [rng.random() for _ in LABELS]
        return {"prior": {l: round(x / sum(w), 3) for l, x in zip(LABELS, w)}, "notes": "small history"}
    if agent.startswith("judge"):
        return {"label": rng.choice(LABELS), "p_true": p, "rationale": words,
                "more_convincing": rng.choice(["prosecutor", "defender", "neither"])}
    if agent == "memorization":
        return {"label": rng.choice(LABELS)}
    return {"label": rng.choice(LABELS), "p_true": p}  # baselines
