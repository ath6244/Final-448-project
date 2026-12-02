"""Per-statement runners for every condition, plus the skip rule and vote aggregation."""
import asyncio
from collections import Counter
from statistics import median_low

from . import agents as A
from .config import LABEL2IDX, LABELS, TEMP_VOTE


def should_skip_rebuttal(p_pros, conf_pros, p_def, conf_def, max_diff=0.15) -> bool:
    """Skip if both honest p_true are strictly on the same side of 0.5, within max_diff, both 'high'."""
    same_side = (p_pros > 0.5 and p_def > 0.5) or (p_pros < 0.5 and p_def < 0.5)
    return same_side and abs(p_pros - p_def) <= max_diff + 1e-9 \
        and conf_pros == "high" and conf_def == "high"


def majority_vote(labels: list) -> str:
    """Plurality label; ties broken by the (low) ordinal median of ALL votes."""
    counts = Counter(labels)
    top = max(counts.values())
    tied = [l for l, c in counts.items() if c == top]
    if len(tied) == 1:
        return tied[0]
    return LABELS[median_low(sorted(LABEL2IDX[l] for l in labels))]


def _base(row):
    return {"id": row["id"], "gold": row["label"]}


async def run_single(client, row, with_meta):
    r = await A.baseline(client, row, with_meta)
    return {**_base(row), "pred": r.out["label"], "p_true": r.out["p_true"], **r.usage()}


async def run_vote_samples(client, row, k):
    rs = await asyncio.gather(*[A.baseline(client, row, True, temperature=TEMP_VOTE, sample_index=i)
                                for i in range(k)])
    return {**_base(row), "samples": [{"pred": r.out["label"], "p_true": r.out["p_true"], **r.usage()}
                                      for r in rs]}


async def run_memorization(client, row):
    r = await A.memorization(client, row)
    return {**_base(row), "pred": r.out["label"], "p_true": None, **r.usage()}


async def run_full(client, row, use_context=True):
    """Full courtroom. Judge is called before AND after rebuttal on identical upstream outputs."""
    ctx_task = asyncio.ensure_future(A.context_analyst(client, row)) if use_context else None
    an = await A.claim_analyzer(client, row)
    pros, defn = await asyncio.gather(A.advocate(client, "prosecutor", row, an.out),
                                      A.advocate(client, "defender", row, an.out))
    ctx = await ctx_task if ctx_task else None
    ctx_out = ctx.out if ctx else None
    skip = should_skip_rebuttal(pros.out["p_true"], pros.out["confidence"],
                                defn.out["p_true"], defn.out["confidence"])
    pre_task = asyncio.ensure_future(A.judge(client, row, an.out, pros.out, defn.out, None, ctx_out))
    reb_p = reb_d = None
    if not skip:
        reb_p, reb_d = await asyncio.gather(
            A.rebuttal(client, "prosecutor", row, pros.out, defn.out, ctx_out),
            A.rebuttal(client, "defender", row, defn.out, pros.out, ctx_out))
    judge_pre = await pre_task
    judge_post = judge_pre if skip else await A.judge(
        client, row, an.out, pros.out, defn.out, (reb_p.out, reb_d.out), ctx_out)
    stages = {"analyzer": an, "prosecutor": pros, "defender": defn, "context": ctx,
              "rebuttal_prosecutor": reb_p, "rebuttal_defender": reb_d,
              "judge_pre": judge_pre, "judge_post": judge_post}
    return {**_base(row), "use_context": use_context, "skip": skip,
            "outputs": {k: (v.out if v else None) for k, v in stages.items()},
            "usage": {k: (v.usage() if v else None) for k, v in stages.items()},
            "json_errors": {k: v.attempts for k, v in stages.items() if v and v.attempts}}


def full_accounting(rec, variant):
    """Tokens/cost/latency/failures for F_full ('post') or A2_no_rebuttal ('pre') from one run record.
    Latency = critical path: max(analyzer + max(P, D), context) [+ max(rebuttals)] + judge."""
    u = rec["usage"]
    stages = ["analyzer", "prosecutor", "defender", "context"]
    if variant == "post":
        stages += ["rebuttal_prosecutor", "rebuttal_defender", "judge_post"]
    else:
        stages += ["judge_pre"]
    used = [u[s] for s in stages if u.get(s)]
    lat = lambda s: u[s]["latency"] if u.get(s) else 0.0
    crit = max(lat("analyzer") + max(lat("prosecutor"), lat("defender")), lat("context"))
    if variant == "post":
        crit += max(lat("rebuttal_prosecutor"), lat("rebuttal_defender")) + lat("judge_post")
    else:
        crit += lat("judge_pre")
    j = rec["outputs"]["judge_post" if variant == "post" else "judge_pre"]
    return {"id": rec["id"], "gold": rec["gold"], "pred": j["label"], "p_true": j["p_true"],
            "in_tok": sum(x["in_tok"] for x in used), "out_tok": sum(x["out_tok"] for x in used),
            "cost": sum(x["cost"] for x in used), "latency": crit,
            "json_fail": sum(x["json_fail"] for x in used)}
