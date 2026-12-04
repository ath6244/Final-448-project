"""Independent recomputation of every reported number (audit part A).

Deliberately imports NOTHING from the project package (fcc/) or scripts/: labels, mappings,
metrics, bootstrap, tests and accounting are re-implemented here from scratch with pandas,
numpy, scikit-learn and scipy. Reads only data/raw/test.tsv, results/preds_*.csv,
results/raw/*.jsonl and results/summary.md.

    python audit/verify.py            # writes audit/verify_report.txt
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "audit" / "verify_report.txt"
LABELS = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
IDX = {l: i for i, l in enumerate(LABELS)}
TRUE_PRIMARY = {"half-true", "mostly-true", "true"}
TRUE_SENS = {"mostly-true", "true"}
CONDS = ["B0_single", "B1_single_meta", "B2_vote_meta_k5", "B2_vote_meta_kmatched", "F_full",
         "A1_no_context", "A2_no_rebuttal", "P_memorization"]
TOL = 0.001
B = 10_000

lines = []
flags = []


def say(s=""):
    print(s)
    lines.append(s)


def flag(msg):
    flags.append(msg)
    say(f"  !! FLAG: {msg}")


# ------------------------------------------------------------------ loading + integrity
def load_test():
    cols = ["id", "label", "statement", "subject", "speaker", "job", "state", "party",
            "barely_true", "false", "half_true", "mostly_true", "pants_fire", "context"]
    df = pd.read_csv(ROOT / "data/raw/test.tsv", sep="\t", header=None, quoting=csv.QUOTE_NONE,
                     dtype=str, keep_default_na=False)
    df.columns = cols
    return df.set_index("id")


def integrity(test, preds):
    say("=" * 100)
    say("A1. INTEGRITY OF PREDICTION FILES")
    say("=" * 100)
    ref_ids = None
    for c, d in preds.items():
        problems = []
        if len(d) != 300:
            problems.append(f"{len(d)} rows")
        if d["id"].duplicated().any():
            problems.append(f"{d['id'].duplicated().sum()} duplicate ids")
        ids = set(d["id"])
        if ref_ids is None:
            ref_ids = ids
        elif ids != ref_ids:
            problems.append(f"id set differs from {CONDS[0]} ({len(ids ^ ref_ids)} ids)")
        counts = d["gold"].value_counts().reindex(LABELS, fill_value=0)
        if not (counts == 50).all():
            problems.append(f"gold counts {counts.to_dict()}")
        missing = [i for i in d["id"] if i not in test.index]
        if missing:
            problems.append(f"{len(missing)} ids not in test.tsv")
        mism = sum(test.loc[i, "label"] != g for i, g in zip(d["id"], d["gold"]) if i in test.index)
        if mism:
            problems.append(f"{mism} gold labels differ from test.tsv")
        bad_pred = (~d["pred"].isin(LABELS)).sum()
        if bad_pred:
            problems.append(f"{bad_pred} preds outside the 6 labels")
        say(f"  {c:24s} rows={len(d)} unique_ids={d['id'].nunique()} gold/label=50x6:"
            f"{'yes' if (counts == 50).all() else 'NO'} gold==test.tsv:{'yes' if not mism else 'NO'}"
            f"  -> {'PASS' if not problems else 'FAIL: ' + '; '.join(problems)}")
        if problems:
            flag(f"{c}: " + "; ".join(problems))


# ------------------------------------------------------------------ metrics (sklearn)
def point_metrics(g, p):
    gi, pi = [IDX[x] for x in g], [IDX[x] for x in p]
    gb = [int(x in TRUE_PRIMARY) for x in g]
    pb = [int(x in TRUE_PRIMARY) for x in p]
    gs = [int(x in TRUE_SENS) for x in g]
    ps = [int(x in TRUE_SENS) for x in p]
    return {
        "acc6": accuracy_score(gi, pi),
        "f1_6": f1_score(gi, pi, average="macro", labels=list(range(6)), zero_division=0),
        "f1_2": f1_score(gb, pb, average="macro", labels=[0, 1], zero_division=0),
        "f1_2s": f1_score(gs, ps, average="macro", labels=[0, 1], zero_division=0),
        "acc2": accuracy_score(gb, pb),
        "mae": mean_absolute_error(gi, pi),
        "qwk": cohen_kappa_score(gi, pi, weights="quadratic"),
    }


# vectorised bootstrap (own implementation, checked against sklearn on the full sample below)
def _cm_batch(g, p, k):
    b, n = g.shape
    codes = (g * k + p) + (np.arange(b)[:, None] * k * k)
    return np.bincount(codes.ravel(), minlength=b * k * k).reshape(b, k, k).astype(float)


def _f1_batch(cm):
    tp = np.einsum("bii->bi", cm)
    denom = cm.sum(1) + cm.sum(2)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1.mean(1)


def _qwk_batch(cm):
    k = cm.shape[1]
    w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    n = cm.sum((1, 2))
    exp = np.einsum("bi,bj->bij", cm.sum(2), cm.sum(1)) / n[:, None, None]
    den = (w * exp).sum((1, 2))
    return np.where(den > 0, 1 - (w * cm).sum((1, 2)) / np.where(den > 0, den, 1), np.nan)


def boot_metrics(gi, pi, idx):
    G, P = gi[idx], pi[idx]
    binp = np.array([int(l in TRUE_PRIMARY) for l in LABELS])
    bins = np.array([int(l in TRUE_SENS) for l in LABELS])
    cm6 = _cm_batch(G, P, 6)
    return {"acc6": (G == P).mean(1), "f1_6": _f1_batch(cm6),
            "f1_2": _f1_batch(_cm_batch(binp[G], binp[P], 2)),
            "f1_2s": _f1_batch(_cm_batch(bins[G], bins[P], 2)),
            "mae": np.abs(G - P).mean(1), "qwk": _qwk_batch(cm6)}


def ci(a):
    a = a[~np.isnan(a)]
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def boot_p(d):
    d = d[~np.isnan(d)]
    return float(min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d))))


def mcnemar_exact(a_ok, b_ok):
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return float(p), b, c


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


# ------------------------------------------------------------------ summary.md parsing
NUM = r"-?\d+\.\d+"


def parse_summary():
    text = (RES / "summary.md").read_text(encoding="utf-8")
    perf, cost, cmp = {}, {}, {}
    sec = None
    for line in text.splitlines():
        if line.startswith("## "):
            sec = line
        if not line.startswith("| ") or line.startswith("| condition") or line.startswith("| F_full vs"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        name = cells[0]
        if sec.startswith("## Performance"):
            def trip(s):
                v = re.findall(NUM, s)
                return [float(x) for x in v]
            perf[name] = {"acc6": trip(cells[1]), "f1_6": trip(cells[2]), "f1_2": trip(cells[3]),
                          "f1_2s": trip(cells[4]), "acc2": trip(cells[5]), "mae": trip(cells[6]),
                          "qwk": trip(cells[7])}
        elif sec.startswith("## Cost"):
            cost[name] = {"in": float(cells[1]), "out": float(cells[2]), "tok": float(cells[3]),
                          "usd": float(cells[4]), "lat": float(cells[5]), "fail": int(cells[6])}
        elif sec.startswith("## Paired"):
            n = lambda s: [float(x) for x in re.findall(NUM, s)]
            d6, pb6, d2, pb2, mc6, mc2 = (n(c) for c in cells[1:7])
            disc = re.search(r"(\d+)/(\d+)", cells[5])
            cmp[name] = {"d6": d6, "pb6": pb6, "d2": d2, "pb2": pb2, "mc6": mc6[:2],
                         "disc": (int(disc.group(1)), int(disc.group(2))), "mc2": mc2}
    m = re.search(r"k = \*\*(\d+)\*\* \(B2 mean tokens/stmt (\d+) vs F_full (\d+)", text)
    return perf, cost, cmp, (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def cmp_row(label, reported, recomputed, tol=TOL):
    diff = abs(reported - recomputed)
    bad = diff > tol
    say(f"  {label:44s} {reported:>10.4f} {recomputed:>10.4f} {diff:>9.5f} {'  <-- DIFF' if bad else ''}")
    if bad:
        flag(f"{label}: summary {reported} vs recomputed {recomputed:.5f}")
    return diff


# ------------------------------------------------------------------ debate stats
def debate(full, b2raw, preds):
    say("=" * 100)
    say("A3. DEBATE STATISTICS RECOMPUTED FROM results/raw/*.jsonl")
    say("=" * 100)
    n = len(full)
    sides = {"prosecutor": 0, "defender": 0, "neither": 0}
    flips = {"unchanged": 0, "wrong->right": 0, "right->wrong": 0, "wrong->wrong": 0}
    skip = 0
    p_post, gold_true_hit = [], 0
    for r in full:
        o, g = r["outputs"], r["gold"]
        sides[o["judge_post"]["more_convincing"]] += 1
        a, b = o["judge_pre"]["label"], o["judge_post"]["label"]
        if a == b:
            flips["unchanged"] += 1
        elif a != g and b == g:
            flips["wrong->right"] += 1
        elif a == g and b != g:
            flips["right->wrong"] += 1
        else:
            flips["wrong->wrong"] += 1
        skip += bool(r["skip"])
        p_post.append(o["judge_post"]["p_true"])
        gold_true_hit += (g == "true" and b == "true")
    changed = n - flips["unchanged"]
    say(f"  statements in FULL.jsonl: {n}")
    say(f"  judge(post) more_convincing: {sides}   [reported prosecutor 165 / defender 62 / neither 73]")
    say(f"  flips: {flips} -> changed {changed}   [reported 12/16/25 of 53]")
    say(f"  skip rate: {skip}/{n} = {skip / n:.1%}   [reported 4.0%]")
    say(f"  mean judge p_true (F_full): {np.mean(p_post):.4f}   [reported 0.353]")
    say(f"  gold 'true' predicted 'true': {gold_true_hit}/50 = {gold_true_hit / 50:.1%}   [reported 4%]")
    if sides != {"prosecutor": 165, "defender": 62, "neither": 73}:
        flag(f"judge sides {sides}")
    if (flips["wrong->right"], flips["right->wrong"], flips["wrong->wrong"]) != (12, 16, 25):
        flag(f"flips {flips}")
    if skip != 12:
        flag(f"skip count {skip}")

    # ECE, binary p_true
    def ece(p, y, bins=10, right_closed=False):
        """Exact-decimal binning: left-closed [0.3, 0.4) or right-closed (0.2, 0.3]."""
        p, y = np.asarray(p, float), np.asarray(y, float)
        s = np.round(p * bins, 9)
        b = (np.ceil(s) - 1) if right_closed else np.floor(s)
        b = np.clip(b, 0, bins - 1).astype(int)
        return sum((b == i).mean() * abs(y[b == i].mean() - p[b == i].mean())
                   for i in range(bins) if (b == i).any())
    for c, rep in (("F_full", 0.177), ("B1_single_meta", 0.141), ("A2_no_rebuttal", 0.158),
                   ("B2_vote_meta_kmatched", 0.126), ("A1_no_context", 0.113)):
        d = preds[c]
        y = d["gold"].isin(TRUE_PRIMARY).astype(int)
        e = ece(d["p_true"], y)
        e_r = ece(d["p_true"], y, right_closed=True)
        on_edge = np.isclose((d["p_true"] * 10) % 1, 0) | np.isclose((d["p_true"] * 10) % 1, 1)
        say(f"  ECE {c:24s} left-closed bins {e:.4f}   [reported {rep}]   right-closed bins {e_r:.4f}"
            f"   ({on_edge.mean():.0%} of p_true exactly on a bin edge)"
            + ("  <-- DIFF" if abs(e - rep) > 0.0015 else ""))
        if abs(e - rep) > 0.0015:
            flag(f"ECE {c}: {e:.4f} vs {rep}")

    # token-matched k, recomputed from raw usage
    f_tok = []
    for r in full:
        u = r["usage"]
        stages = ["analyzer", "prosecutor", "defender", "context", "rebuttal_prosecutor",
                  "rebuttal_defender", "judge_post"]
        f_tok.append(sum(u[s]["in_tok"] + u[s]["out_tok"] for s in stages if u.get(s)))
    f_mean = float(np.mean(f_tok))
    kmax = min(len(r["samples"]) for r in b2raw)
    per_k = {k: float(np.mean([sum(s["in_tok"] + s["out_tok"] for s in r["samples"][:k]) for r in b2raw]))
             for k in range(1, kmax + 1)}
    best = min(per_k, key=lambda k: abs(per_k[k] - f_mean))
    say(f"  F_full mean tokens/stmt from raw usage: {f_mean:.1f}   [reported 4995]")
    say(f"  B2 mean tokens/stmt by k: " + ", ".join(f"k{k}={v:.0f}" for k, v in per_k.items()))
    say(f"  closest k = {best} ({per_k[best]:.1f} tokens)   [reported k=12, 4932]; samples stored per statement: {kmax}")
    say(f"  note: k=13 would be ~{per_k[kmax] + per_k[1]:.0f} tokens, further from F than k=12")
    if best != 12 or round(f_mean) != 4995 or round(per_k[12]) != 4932:
        flag("matched-k numbers differ")


def main():
    test = load_test()
    preds = {c: pd.read_csv(RES / f"preds_{c}.csv", dtype={"id": str, "gold": str, "pred": str})
             for c in CONDS}
    extra = sorted(p.stem for p in RES.glob("preds_*.csv"))
    say(f"prediction files found: {extra}")
    integrity(test, preds)

    perf, cost, cmp, mk = parse_summary()
    ids = preds["F_full"]["id"].tolist()
    for c in CONDS:  # align
        preds[c] = preds[c].set_index("id").loc[ids].reset_index()
    gold = preds["F_full"]["gold"].tolist()
    gi = np.array([IDX[x] for x in gold])
    idx = np.random.default_rng(0).integers(0, len(ids), size=(B, len(ids)))

    say("=" * 100)
    say("A2. METRICS: summary.md vs independent recomputation (|diff| > 0.001 flagged;")
    say("    summary values are rounded to 3 dp, so diffs up to 0.0005 are rounding)")
    say("=" * 100)
    say(f"  {'quantity':44s} {'summary':>10s} {'recomp':>10s} {'|diff|':>9s}")
    boots, pts = {}, {}
    maxdiff = 0.0
    for c in CONDS:
        d = preds[c]
        pts[c] = pm = point_metrics(gold, d["pred"].tolist())
        boots[c] = bm = boot_metrics(gi, np.array([IDX[x] for x in d["pred"]]), idx)
        # sanity: vectorised metric == sklearn on the unresampled data
        full_idx = np.arange(len(ids))[None, :]
        chk = boot_metrics(gi, np.array([IDX[x] for x in d["pred"]]), full_idx)
        for m in ("f1_6", "f1_2", "qwk"):
            assert abs(chk[m][0] - pm[m]) < 1e-9, (c, m)
        say(f"  -- {c}")
        rep = perf[c]
        for m in ("acc6", "f1_6", "f1_2", "f1_2s", "mae", "qwk"):
            lo, hi = ci(bm[m])
            maxdiff = max(maxdiff, cmp_row(f"{m} point", rep[m][0], pm[m]),
                          cmp_row(f"{m} CI low", rep[m][1], lo), cmp_row(f"{m} CI high", rep[m][2], hi))
        maxdiff = max(maxdiff, cmp_row("acc binary", rep["acc2"][0], pm["acc2"]))
        maxdiff = max(maxdiff, cmp_row("$ / statement", cost[c]["usd"], d["cost"].mean(), tol=1e-6))
        maxdiff = max(maxdiff, cmp_row("total tokens / statement", cost[c]["tok"],
                                       (d["in_tok"] + d["out_tok"]).mean(), tol=0.51))
        if int(d["json_fail"].sum()) != cost[c]["fail"]:
            flag(f"{c} json_fail {int(d['json_fail'].sum())} vs {cost[c]['fail']}")

    say("=" * 100)
    say("A2b. PAIRED TESTS vs F_full (paired bootstrap on macro-F1 diff, exact McNemar, Holm)")
    say("=" * 100)
    others = [c for c in CONDS if c != "F_full"]
    fF = preds["F_full"]["pred"].tolist()
    rows = []
    for c in others:
        pc = preds[c]["pred"].tolist()
        d6 = boots["F_full"]["f1_6"] - boots[c]["f1_6"]
        d2 = boots["F_full"]["f1_2"] - boots[c]["f1_2"]
        okF = np.array([a == g for a, g in zip(fF, gold)])
        okC = np.array([a == g for a, g in zip(pc, gold)])
        bF = np.array([(a in TRUE_PRIMARY) == (g in TRUE_PRIMARY) for a, g in zip(fF, gold)])
        bC = np.array([(a in TRUE_PRIMARY) == (g in TRUE_PRIMARY) for a, g in zip(pc, gold)])
        p6, nb, nc = mcnemar_exact(okF, okC)
        p2, _, _ = mcnemar_exact(bF, bC)
        rows.append(dict(c=c, d6=pts["F_full"]["f1_6"] - pts[c]["f1_6"], ci6=ci(d6), pb6=boot_p(d6),
                         d2=pts["F_full"]["f1_2"] - pts[c]["f1_2"], ci2=ci(d2), pb2=boot_p(d2),
                         mc6=p6, disc=(nb, nc), mc2=p2))
    for key in ("pb6", "pb2", "mc6", "mc2"):
        adj = holm([r[key] for r in rows])
        for r, a in zip(rows, adj):
            r[key + "_h"] = a
    for r in rows:
        rep = cmp[r["c"]]
        say(f"  -- F_full vs {r['c']}")
        cmp_row("delta macro-F1 6-way", rep["d6"][0], r["d6"])
        cmp_row("  CI low", rep["d6"][1], r["ci6"][0]); cmp_row("  CI high", rep["d6"][2], r["ci6"][1])
        cmp_row("  p boot", rep["pb6"][0], r["pb6"]); cmp_row("  p boot Holm", rep["pb6"][1], r["pb6_h"])
        cmp_row("delta macro-F1 binary", rep["d2"][0], r["d2"])
        cmp_row("  p boot", rep["pb2"][0], r["pb2"]); cmp_row("  p boot Holm", rep["pb2"][1], r["pb2_h"])
        cmp_row("McNemar 6-way p", rep["mc6"][0], r["mc6"]); cmp_row("McNemar 6-way p Holm", rep["mc6"][1], r["mc6_h"])
        cmp_row("McNemar binary p", rep["mc2"][0], r["mc2"]); cmp_row("McNemar binary p Holm", rep["mc2"][1], r["mc2_h"])
        if tuple(rep["disc"]) != tuple(r["disc"]):
            flag(f"discordant pairs {r['c']}: {rep['disc']} vs {r['disc']}")
    sig = [(r["c"], k) for r in rows for k in ("pb6_h", "pb2_h", "mc6_h", "mc2_h") if r[k] < 0.05]
    say(f"  significant after Holm (alpha 0.05): {sig}")

    full = [json.loads(l) for l in open(RES / "raw/FULL.jsonl", encoding="utf-8")]
    b2raw = [json.loads(l) for l in open(RES / "raw/B2.jsonl", encoding="utf-8")]
    debate(full, b2raw, preds)
    if mk:
        say(f"  summary.md matched-k line: k={mk[0]}, B2 {mk[1]} vs F {mk[2]}")

    say("=" * 100)
    say(f"RESULT: {len(flags)} flag(s)")
    for f in flags:
        say(f"  - {f}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT}")
    return len(flags)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
