"""Prompt rendering, JSON validation with one retry + fallback, and the individual agent calls."""
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from string import Template

from .config import LABELS, PROMPTS_DIR, RETRY_SAMPLE_OFFSET, TEMP_AGENT
from .data import format_metadata


@lru_cache(maxsize=None)
def _read(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def render(prompt: str, **kw) -> list:
    """prompts/<prompt>.txt has '### SYSTEM' and '### USER' sections filled via string.Template."""
    kw.setdefault("label_definitions", _read("label_definitions.txt"))
    kw.setdefault("p_true_definition", _read("p_true_definition.txt"))
    text = _read(f"{prompt}.txt")
    sys_part, user_part = text.split("### USER")
    sys_part = sys_part.replace("### SYSTEM", "")
    fill = lambda s: re.sub(r"\n{3,}", "\n\n", Template(s).substitute(**kw)).strip()
    return [{"role": "system", "content": fill(sys_part)}, {"role": "user", "content": fill(user_part)}]


# ---------------------------------------------------------------- validation
class Invalid(ValueError):
    pass


_LABEL_ALIASES = {"pants on fire": "pants-fire", "pants-on-fire": "pants-fire", "pants fire": "pants-fire",
                  "mostly false": "barely-true", "mostly-false": "barely-true", "barely true": "barely-true",
                  "half true": "half-true", "mostly true": "mostly-true"}


def norm_label(x) -> str:
    if isinstance(x, bool):  # models occasionally emit the JSON literal true/false for those labels
        return "true" if x else "false"
    s = str(x).strip().lower().replace("_", "-")
    s = _LABEL_ALIASES.get(s, s)
    if s not in LABELS:
        raise Invalid(f"bad label {x!r}")
    return s


def _prob(x) -> float:
    try:
        p = float(x)
    except (TypeError, ValueError):
        raise Invalid(f"bad prob {x!r}")
    if not 0.0 <= p <= 1.0:
        raise Invalid(f"prob out of range {p}")
    return p


def _conf(x) -> str:
    s = str(x).strip().lower()
    if s not in ("low", "medium", "high"):
        raise Invalid(f"bad confidence {x!r}")
    return s


def _str(d, k) -> str:
    v = d.get(k)
    if not isinstance(v, str) or not v.strip():
        raise Invalid(f"missing {k}")
    return v.strip()


def _list(d, k) -> list:
    v = d.get(k, [])
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        raise Invalid(f"bad list {k}")
    return [str(x) for x in v]


def v_analyzer(d):
    return {"core_claim": _str(d, "core_claim"), "sub_claims": _list(d, "sub_claims"),
            "vague_wording": _list(d, "vague_wording"), "evidence_needed": _list(d, "evidence_needed")}


def v_advocate(d):
    return {"argument": _str(d, "argument"), "key_points": _list(d, "key_points"),
            "p_true": _prob(d.get("p_true")), "confidence": _conf(d.get("confidence")),
            "honest_assessment": str(d.get("honest_assessment", ""))}


def v_rebuttal(d):
    return {"rebuttal": _str(d, "rebuttal"), "p_true": _prob(d.get("p_true")),
            "confidence": _conf(d.get("confidence")), "honest_assessment": str(d.get("honest_assessment", ""))}


def v_context(d):
    pr = d.get("prior")
    if not isinstance(pr, dict):
        raise Invalid("prior not an object")
    pr = {norm_label(k): float(v) for k, v in pr.items()}
    vals = [max(0.0, pr.get(l, 0.0)) for l in LABELS]
    if sum(vals) <= 0:
        raise Invalid("prior sums to 0")
    return {"prior": {l: v / sum(vals) for l, v in zip(LABELS, vals)}, "notes": str(d.get("notes", ""))}


def v_judge(d):
    mc = str(d.get("more_convincing", "")).strip().lower()
    if mc not in ("prosecutor", "defender", "neither"):
        raise Invalid(f"bad more_convincing {mc!r}")
    return {"label": norm_label(d.get("label")), "p_true": _prob(d.get("p_true")),
            "rationale": _str(d, "rationale"), "more_convincing": mc,
            "own_assessment": str(d.get("own_assessment", ""))}


def v_baseline(d):
    return {"label": norm_label(d.get("label")), "p_true": _prob(d.get("p_true"))}


def v_memorization(d):
    return {"label": norm_label(d.get("label"))}


FALLBACKS = {
    "advocate": {"argument": "", "key_points": [], "p_true": 0.5, "confidence": "low"},
    "rebuttal": {"rebuttal": "", "p_true": 0.5, "confidence": "low"},
    "context": {"prior": {l: 1 / 6 for l in LABELS}, "notes": "(unavailable)"},
    "judge": {"label": "half-true", "p_true": 0.5, "rationale": "", "more_convincing": "neither"},
    "baseline": {"label": "half-true", "p_true": 0.5},
    "memorization": {"label": "half-true"},
}


@dataclass
class CallResult:
    out: dict
    in_tok: int = 0
    out_tok: int = 0
    latency: float = 0.0
    cost: float = 0.0
    json_fail: int = 0  # 1 if both attempts failed and the fallback was used
    attempts: list = field(default_factory=list)
    cached: bool = True  # True if every attempt was served from the cache

    def usage(self):
        return {"in_tok": self.in_tok, "out_tok": self.out_tok, "latency": self.latency,
                "cost": self.cost, "json_fail": self.json_fail, "cached": self.cached}


def parse(text, validator):
    try:
        d = json.loads(text)
    except json.JSONDecodeError as e:
        raise Invalid(f"json: {e}")
    if not isinstance(d, dict):
        raise Invalid("not an object")
    return validator(d)


async def call_json(client, agent, messages, validator, fallback, temperature=TEMP_AGENT,
                    sample_index=0) -> CallResult:
    res = CallResult(out={})
    for attempt in range(2):
        si = sample_index + attempt * RETRY_SAMPLE_OFFSET
        r = await client.chat(messages, temperature, sample_index=si, agent=agent)
        res.in_tok += r.in_tok
        res.out_tok += r.out_tok
        res.latency += r.latency
        res.cost += r.cost
        res.cached = res.cached and r.cached
        try:
            res.out = parse(r.text, validator)
            return res
        except Invalid as e:
            res.attempts.append(f"{e}: {r.text[:200]}")
    res.out = dict(fallback)
    res.json_fail = 1
    return res


# ---------------------------------------------------------------- agent calls
def fmt_analysis(a: dict) -> str:
    j = lambda xs: "; ".join(xs) if xs else "none"
    return (f"Core claim: {a['core_claim']}\nSub-claims: {j(a['sub_claims'])}\n"
            f"Vague wording: {j(a['vague_wording'])}\nEvidence needed: {j(a['evidence_needed'])}")


def fmt_argument(a: dict) -> str:
    pts = "\n".join(f"- {p}" for p in a["key_points"])
    return f"{a['argument']}\nKey points:\n{pts}" if pts else a["argument"]


def fmt_context(c: dict) -> str:
    pr = ", ".join(f"{l}: {c['prior'][l]:.2f}" for l in LABELS)
    return (f"Context report on the speaker (a base rate, not evidence about this claim):\n"
            f"Prior over ratings: {pr}\nNotes: {c['notes']}")


async def claim_analyzer(client, row):
    msgs = render("claim_analyzer", statement=row["statement"], subject=row["subject"] or "unknown",
                  venue=row["context"] or "unknown")
    fb = {"core_claim": row["statement"], "sub_claims": [], "vague_wording": [], "evidence_needed": []}
    return await call_json(client, "claim_analyzer", msgs, v_analyzer, fb)


async def advocate(client, role, row, analysis):
    msgs = render(role, statement=row["statement"], analysis=fmt_analysis(analysis))
    return await call_json(client, role, msgs, v_advocate, FALLBACKS["advocate"])


async def context_analyst(client, row):
    msgs = render("context_analyst", metadata=format_metadata(row), venue=row["context"] or "unknown")
    return await call_json(client, "context_analyst", msgs, v_context, FALLBACKS["context"])


async def rebuttal(client, role, row, own, opponent, context):
    side = "the statement is false or misleading" if role == "prosecutor" else "the statement is accurate"
    opp = "defender" if role == "prosecutor" else "prosecutor"
    msgs = render("rebuttal", role=role.capitalize(), side=side, statement=row["statement"],
                  own_argument=fmt_argument(own), opponent=opp.capitalize(),
                  opponent_argument=fmt_argument(opponent),
                  context_section=("\n" + fmt_context(context)) if context else "")
    fb = dict(FALLBACKS["rebuttal"], p_true=own["p_true"], confidence=own["confidence"])
    return await call_json(client, f"rebuttal_{role}", msgs, v_rebuttal, fb)


async def judge(client, row, analysis, pros, defn, rebuttals, context):
    if rebuttals:
        rp, rd = rebuttals
        reb = f"Rebuttal round:\nProsecutor's rebuttal: {rp['rebuttal']}\nDefender's rebuttal: {rd['rebuttal']}"
    else:
        reb = "Rebuttal round: none."
    msgs = render("judge", statement=row["statement"], subject=row["subject"] or "unknown",
                  venue=row["context"] or "unknown", analysis=fmt_analysis(analysis),
                  prosecutor=fmt_argument(pros), defender=fmt_argument(defn), rebuttals=reb,
                  context_section=fmt_context(context) if context else "")
    return await call_json(client, "judge", msgs, v_judge, FALLBACKS["judge"])


async def baseline(client, row, with_meta, temperature=TEMP_AGENT, sample_index=0):
    msgs = render("baseline", statement=row["statement"], subject=row["subject"] or "unknown",
                  venue=row["context"] or "unknown",
                  metadata_section=("\n" + format_metadata(row)) if with_meta else "")
    return await call_json(client, "baseline", msgs, v_baseline, FALLBACKS["baseline"],
                           temperature=temperature, sample_index=sample_index)


async def memorization(client, row):
    msgs = render("memorization", statement=row["statement"])
    return await call_json(client, "memorization", msgs, v_memorization, FALLBACKS["memorization"])
