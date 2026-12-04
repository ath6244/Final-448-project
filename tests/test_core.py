import asyncio

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score, f1_score

from fcc import metrics as M
from fcc.agents import Invalid, call_json, norm_label, render, v_baseline
from fcc.config import binary
from fcc.data import HIST_PREFIX, correct_history, format_metadata
from fcc.llm import LLMClient, cache_key
from fcc.pipeline import majority_vote, should_skip_rebuttal


def _row(label, **counts):
    base = dict(id="1", label=label, statement="s", subject="x", speaker="sp", job="", state="",
                party="none", barely_true=0, false=0, half_true=0, mostly_true=0, pants_fire=0, context="")
    base.update(counts)
    return base


# ---------------------------------------------------------------- leakage correction
def test_leakage_correction_subtracts_own_bucket():
    df = pd.DataFrame([_row("false", false=3, barely_true=2),
                       _row("pants-fire", pants_fire=1),
                       _row("true", false=4, mostly_true=1),      # no 'true' bucket -> unchanged
                       _row("half-true", half_true=0, false=2)])  # floor at 0
    c = correct_history(df)
    assert c.loc[0, HIST_PREFIX + "false"] == 2 and c.loc[0, HIST_PREFIX + "barely_true"] == 2
    assert c.loc[1, HIST_PREFIX + "pants_fire"] == 0 and c.loc[1, HIST_PREFIX + "total"] == 0
    assert c.loc[2, HIST_PREFIX + "false"] == 4 and c.loc[2, HIST_PREFIX + "total"] == 5
    assert c.loc[3, HIST_PREFIX + "half_true"] == 0 and c.loc[3, HIST_PREFIX + "total"] == 2


def test_metadata_uses_corrected_counts_only():
    c = correct_history(pd.DataFrame([_row("false", false=7)])).iloc[0]
    txt = format_metadata(c)
    assert "false: 6" in txt and "total: 6" in txt and "false: 7" not in txt


# ---------------------------------------------------------------- binary mapping
def test_binary_mapping():
    assert [binary(l) for l in ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]] \
        == [0, 0, 0, 1, 1, 1]
    assert binary("half-true", sensitivity=True) == 0 and binary("mostly-true", sensitivity=True) == 1


def test_label_normalization():
    assert norm_label("Pants on Fire") == "pants-fire"
    assert norm_label("mostly_false") == "barely-true"
    with pytest.raises(Invalid):
        norm_label("maybe")


def test_json_boolean_labels_accepted():
    assert norm_label(True) == "true" and norm_label(False) == "false"
    assert v_baseline({"label": True, "p_true": 0.85}) == {"label": "true", "p_true": 0.85}
    with pytest.raises(Invalid):
        norm_label(None)


# ---------------------------------------------------------------- voting
def test_majority_vote_plurality():
    assert majority_vote(["false", "false", "true", "half-true", "false"]) == "false"


def test_majority_vote_tie_uses_ordinal_median():
    # tie between pants-fire(0) and true(5) x2 each, plus half-true(3): median_low of [0,0,3,5,5] = 3
    assert majority_vote(["pants-fire", "true", "pants-fire", "true", "half-true"]) == "half-true"
    # even k tie: [1,1,4,4] -> median_low = 1 -> false
    assert majority_vote(["false", "mostly-true", "false", "mostly-true"]) == "false"


# ---------------------------------------------------------------- skip rule
@pytest.mark.parametrize("pp,cp,pd_,cd,expected", [
    (0.8, "high", 0.9, "high", True),
    (0.2, "high", 0.1, "high", True),
    (0.8, "high", 0.95, "high", True),    # diff exactly 0.15
    (0.8, "high", 0.96, "high", False),   # diff > 0.15
    (0.45, "high", 0.55, "high", False),  # opposite sides
    (0.5, "high", 0.6, "high", False),    # 0.5 is not on a side
    (0.8, "medium", 0.9, "high", False),
])
def test_skip_rule(pp, cp, pd_, cd, expected):
    assert should_skip_rebuttal(pp, cp, pd_, cd) is expected


# ---------------------------------------------------------------- cache + json retry
def test_cache_hit_costs_nothing(tmp_path):
    async def go():
        c = LLMClient(dry_run=True, cache_path=tmp_path / "c.sqlite", max_usd=1.0)
        msgs = [{"role": "user", "content": "hello JSON"}]
        r1 = await c.chat(msgs, 0.3, 0, agent="baseline")
        spent = c.spent
        r2 = await c.chat(msgs, 0.3, 0, agent="baseline")
        r3 = await c.chat(msgs, 0.3, 1, agent="baseline")  # different sample_index -> new call
        return c, spent, r1, r2, r3
    c, spent, r1, r2, r3 = asyncio.run(go())
    assert not r1.cached and r2.cached and not r3.cached
    assert r1.text == r2.text and (r1.in_tok, r1.out_tok) == (r2.in_tok, r2.out_tok)
    assert c.n_fresh == 2 and c.n_cached == 1
    assert c.spent == pytest.approx(spent + r3.cost)


def test_cache_key_sensitivity():
    m = [{"role": "user", "content": "x"}]
    k = cache_key("m", m, 0.3, 0)
    assert k == cache_key("m", m, 0.3, 0)
    assert len({k, cache_key("m2", m, 0.3, 0), cache_key("m", m, 0.7, 0), cache_key("m", m, 0.3, 1)}) == 4


class _FakeClient:
    def __init__(self, texts):
        self.texts, self.calls = list(texts), []

    async def chat(self, messages, temperature, sample_index=0, agent=""):
        from fcc.llm import RawResult
        self.calls.append(sample_index)
        return RawResult(self.texts.pop(0), 10, 5, 0.1, False, 0.0)


def test_json_retry_then_fallback():
    fc = _FakeClient(["nope", '{"label": "false", "p_true": 0.2}'])
    r = asyncio.run(call_json(fc, "baseline", [], v_baseline, {"label": "half-true", "p_true": 0.5}))
    assert r.out == {"label": "false", "p_true": 0.2} and r.json_fail == 0 and fc.calls == [0, 1000]
    fc = _FakeClient(["nope", '{"label": "maybe"}'])
    r = asyncio.run(call_json(fc, "baseline", [], v_baseline, {"label": "half-true", "p_true": 0.5}))
    assert r.json_fail == 1 and r.out["label"] == "half-true" and r.in_tok == 20


def test_spend_cap(tmp_path):
    from fcc.llm import SpendCapExceeded

    async def go():
        c = LLMClient(dry_run=True, cache_path=tmp_path / "c.sqlite", max_usd=0.0)
        await c.chat([{"role": "user", "content": "x"}], 0.3, 0, agent="baseline")
    with pytest.raises(SpendCapExceeded):
        asyncio.run(go())


# ---------------------------------------------------------------- prompts + metrics
def test_identical_label_block_in_all_label_prompts():
    from fcc.agents import _read
    block = _read("label_definitions.txt")
    kw = dict(statement="s", subject="x", venue="v", metadata_section="", analysis="a", prosecutor="p",
              defender="d", rebuttals="", context_section="")
    for p in ("baseline", "judge", "memorization"):
        assert block in render(p, **kw)[0]["content"]


def test_metrics_match_sklearn():
    rng = np.random.default_rng(1)
    g, p = rng.integers(0, 6, 300), rng.integers(0, 6, 300)
    m = M.all_metrics(g, p)
    assert m["f1_6"] == pytest.approx(f1_score(g, p, average="macro", labels=range(6), zero_division=0))
    assert m["qwk"] == pytest.approx(cohen_kappa_score(g, p, weights="quadratic"))
    assert m["mae"] == pytest.approx(np.abs(g - p).mean())


def test_ece_perfect_and_bad():
    assert M.ece([1.0, 0.0, 1.0], [1, 0, 1]) == pytest.approx(0.0)
    assert M.ece([0.9] * 10, [0] * 10) == pytest.approx(0.9)


def test_offline_mode_serves_cache_and_refuses_misses(tmp_path):
    from fcc.llm import CacheMiss

    async def go():
        warm = LLMClient(dry_run=True, cache_path=tmp_path / "c.sqlite")
        msgs = [{"role": "user", "content": "cached JSON"}]
        await warm.chat(msgs, 0.3, 0, agent="baseline")
        off = LLMClient(dry_run=True, cache_path=tmp_path / "c.sqlite", offline=True)
        r = await off.chat(msgs, 0.3, 0, agent="baseline")
        assert r.cached and off.n_fresh == 0
        await off.chat([{"role": "user", "content": "never seen"}], 0.3, 0, agent="baseline")
    with pytest.raises(CacheMiss):
        asyncio.run(go())
