"""Audit part B: bug hunt against the raw evidence (the SQLite cache of every prompt/response,
results/raw/*.jsonl, results/preds_*.csv, data/). Does not import the project package.

    python audit/bughunt.py        # writes audit/bughunt_report.txt
"""
import csv
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median_low

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import (B, IDX, LABELS, TRUE_PRIMARY, boot_metrics, boot_p, ci, mcnemar_exact,  # noqa: E402
                    point_metrics)

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "audit" / "bughunt_report.txt"
HCOLS = ["barely_true", "false", "half_true", "mostly_true", "pants_fire"]
OWN = {"barely-true": "barely_true", "false": "false", "half-true": "half_true",
       "mostly-true": "mostly_true", "pants-fire": "pants_fire"}
lines, verdicts = [], []


def say(s=""):
    print(s)
    lines.append(s)


def verdict(name, ok, evidence):
    tag = "PASS" if ok else "FAIL"
    verdicts.append((name, tag, evidence))
    say(f"\n>>> {tag}: {name}\n    {evidence}")


def header(t):
    say("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


# ------------------------------------------------------------------ load evidence
def load():
    sample = pd.read_csv(ROOT / "data/sample_300.csv", dtype=str, keep_default_na=False)
    valid = pd.read_csv(ROOT / "data/valid_30.csv", dtype=str, keep_default_na=False)
    cols = ["id", "label", "statement", "subject", "speaker", "job", "state", "party",
            *HCOLS, "context"]
    test = pd.read_csv(ROOT / "data/raw/test.tsv", sep="\t", header=None, quoting=csv.QUOTE_NONE,
                       dtype=str, keep_default_na=False)
    test.columns = cols
    con = sqlite3.connect(str(ROOT / "cache/llm_cache.sqlite"))
    rows = con.execute("SELECT key, model, agent, temperature, sample_index, messages, response, "
                       "created FROM calls").fetchall()
    calls = []
    for key, model, agent, temp, si, msgs, resp, created in rows:
        m = json.loads(msgs)
        calls.append({"key": key, "model": model, "agent": agent, "temp": temp, "si": si,
                      "system": m[0]["content"], "user": m[1]["content"], "resp": resp,
                      "created": created})
    return sample, valid, test.set_index("id"), calls


def statement_of(user):
    m = re.search(r'^Statement: "(.*)"$', user, flags=re.M)
    return m.group(1) if m else None


def version_of(c):
    s = c["system"]
    if c["agent"] == "judge":
        return "v2" if "own_assessment" in s else ("v1" if "whole scale" in s else "v0")
    if c["agent"] in ("prosecutor", "defender") or c["agent"].startswith("rebuttal"):
        return "v1/v2" if "honest_assessment" in s else "v0"
    if c["agent"] in ("baseline", "memorization", "context_analyst"):
        return "v1/v2" if "whole scale" in s else "v0"
    return "v0-v2 (unchanged)"  # claim analyzer never changed


def condition_of(c):
    a = c["agent"]
    if a == "baseline":
        if c["temp"] == 0.7:
            return "B2"
        return "B1" if "\nSpeaker: " in c["user"] else "B0"
    if a == "memorization":
        return "P"
    if a == "judge":
        side = "F" if "Context report on the speaker" in c["user"] else "A1"
        return side + ("_pre" if "Rebuttal round: none." in c["user"] else "_post")
    return a


def main():
    sample, valid, test, calls = load()
    stmt2id = dict(zip(sample["statement"], sample["id"]))
    valid_stmts = set(valid["statement"])
    for c in calls:
        c["stmt"] = statement_of(c["user"])
        c["sid"] = stmt2id.get(c["stmt"])
        c["ver"] = version_of(c)
        c["cond"] = condition_of(c)
    main_calls = [c for c in calls if c["sid"] and c["ver"] in ("v2", "v1/v2", "v0-v2 (unchanged)")]
    full = {json.loads(l)["id"]: json.loads(l) for l in open(RES / "raw/FULL.jsonl", encoding="utf-8")}
    a1 = {json.loads(l)["id"]: json.loads(l) for l in open(RES / "raw/A1.jsonl", encoding="utf-8")}
    b2 = {json.loads(l)["id"]: json.loads(l) for l in open(RES / "raw/B2.jsonl", encoding="utf-8")}
    preds = {p.stem.replace("preds_", ""): pd.read_csv(p, dtype=str, keep_default_na=False)
             for p in RES.glob("preds_*.csv")}
    say(f"cache rows: {len(calls)}; rows on the 300 test-sample statements with the final prompts: "
        f"{len(main_calls)}")

    # ---------------------------------------------------------------- B1 label parsing
    header("B1. LABEL PARSING: raw label strings in every label-producing call of the main run")
    alias = {"pants on fire": "pants-fire", "pants-on-fire": "pants-fire", "pants fire": "pants-fire",
             "mostly false": "barely-true", "mostly-false": "barely-true", "barely true": "barely-true",
             "half true": "half-true", "mostly true": "mostly-true"}
    stats = defaultdict(Counter)
    odd = []
    for c in main_calls:
        if c["cond"] not in ("B0", "B1", "B2", "P", "F_pre", "F_post", "A1_pre", "A1_post"):
            continue
        if c["cond"] == "B2" and c["si"] % 1000 >= 12:
            continue
        kind = "retry attempt" if c["si"] >= 1000 else "first attempt"
        try:
            raw = json.loads(c["resp"]).get("label")
        except json.JSONDecodeError:
            stats[c["cond"]][f"{kind}: invalid JSON"] += 1
            odd.append((c, "invalid JSON"))
            continue
        if isinstance(raw, bool):
            stats[c["cond"]][f"{kind}: JSON boolean"] += 1
            odd.append((c, f"JSON boolean {raw!r} accepted as label {str(raw).lower()!r}"))
        elif raw in LABELS:
            stats[c["cond"]][f"{kind}: exact"] += 1
        else:
            s = str(raw).strip().lower().replace("_", "-")
            s = alias.get(s, s)
            if s in LABELS:
                stats[c["cond"]][f"{kind}: normalized"] += 1
                odd.append((c, f"normalized {raw!r} -> {s!r}"))
            else:
                stats[c["cond"]][f"{kind}: unparseable"] += 1
                odd.append((c, f"unparseable label {raw!r}"))
    for k in sorted(stats):
        say(f"  {k:8s} {dict(stats[k])}")
    for c, why in odd[:20]:
        say(f"  [{c['cond']} id={c['sid']} si={c['si']}] {why}: {c['resp'][:200]}")
    fails = {k: int(pd.to_numeric(v["json_fail"]).sum()) for k, v in preds.items()}
    say(f"  json_fail (fallback label used) per condition in preds: {fails}")
    n_odd = len(odd)
    verdict("label parsing", n_odd == 0 and sum(fails.values()) == 0,
            f"{sum(sum(v.values()) for v in stats.values())} label outputs inspected; {n_odd} needed "
            f"normalization or were unparseable; {sum(fails.values())} fallbacks to the default label")

    # ---------------------------------------------------------------- B2 distributions
    header("B2. PREDICTION DISTRIBUTION PER CONDITION (counts over pants-fire .. true; gold = 50 each)")
    worst = []
    for k in ["B0_single", "B1_single_meta", "B2_vote_meta_k5", "B2_vote_meta_kmatched", "F_full",
              "A1_no_context", "A2_no_rebuttal", "P_memorization"]:
        cnt = preds[k]["pred"].value_counts().reindex(LABELS, fill_value=0)
        top = cnt.max() / 300
        worst.append((k, cnt.idxmax(), top))
        say(f"  {k:24s} {list(cnt.values)}  max share {top:.0%} ({cnt.idxmax()})"
            + ("   <-- > 40%" if top > 0.40 else ""))
    hdef = {k: (preds[k]["pred"] == "half-true").mean() for k in preds}
    say(f"  share predicted 'half-true' (the fallback label): " + ", ".join(f"{k} {v:.0%}" for k, v in hdef.items()))
    over = [w for w in worst if w[2] > 0.40]
    verdict("no condition predicts one label > 40%", not over,
            "over 40%: " + (", ".join(f"{k} {l} {s:.0%}" for k, l, s in over) if over else "none")
            + f"; highest is {max(worst, key=lambda w: w[2])}")

    # ---------------------------------------------------------------- B3 leakage
    header("B3. LEAKAGE: raw vs corrected history and what the models actually received")
    smp = sample.set_index("id")
    fmt = lambda h: (f"pants-fire: {h['pants_fire']}, false: {h['false']}, barely-true: {h['barely_true']}, "
                     f"half-true: {h['half_true']}, mostly-true: {h['mostly_true']};")
    by_stmt = defaultdict(list)
    for c in calls:
        if c["sid"]:
            by_stmt[c["sid"]].append(c)
    ctx_calls = [c for c in calls if c["agent"] == "context_analyst"]
    corr_bad, raw_hits, raw_hits_ctx, checked = 0, [], [], 0
    rng = np.random.default_rng(0)
    show = set(rng.choice(sample["id"].to_numpy(), 20, replace=False))
    for sid, r in smp.iterrows():
        raw = {c: int(test.loc[sid, c]) for c in HCOLS}
        corr = {c: int(r["hist_" + c]) for c in HCOLS}
        exp = dict(raw)
        if r["label"] in OWN:
            exp[OWN[r["label"]]] = max(0, exp[OWN[r["label"]]] - 1)
        corr_bad += exp != corr
        b1_prompts = [c for c in by_stmt[sid] if c["cond"] in ("B1", "B2")]
        rec_line = next((l for c in b1_prompts for l in c["user"].splitlines() if "record on their OTHER" in l), "")
        mine_ctx = [c for c in ctx_calls if f"Speaker: {r['speaker'] or 'unknown'}\n" in c["user"]
                    and c["user"].rstrip().endswith(f"Venue: {r['context'] or 'unknown'}")]
        ctx_line = next((l for c in mine_ctx for l in c["user"].splitlines() if "record on their OTHER" in l), "")
        if raw != corr:
            checked += 1
            pat = fmt(raw)
            if any(pat in c["user"] for c in by_stmt[sid]):
                raw_hits.append(sid)
            # context prompts have no statement text: a hit only matters if no other sample row by the
            # same speaker+venue legitimately has these counts as its corrected history
            pool = pd.concat([sample, valid]).set_index("id")
            same = pool[(pool["speaker"] == r["speaker"]) & (pool["context"] == r["context"])]
            legit = any(fmt({c: int(o["hist_" + c]) for c in HCOLS}) == pat for _, o in same.iterrows())
            if any(pat in c["user"] for c in mine_ctx) and not legit:
                raw_hits_ctx.append(sid)
        if sid in show:
            say(f"\n  id={sid} gold={r['label']} speaker={r['speaker']}")
            say(f"    raw (test.tsv):  {fmt(raw)} total {sum(raw.values())}")
            say(f"    corrected (csv): {fmt(corr)} total {r['hist_total']}")
            say(f"    B1/B2 prompt:    {rec_line.split(': ', 1)[-1] if rec_line else '(not found)'}")
            say(f"    Context prompt:  {ctx_line.split(': ', 1)[-1] if ctx_line else '(not found)'}"
                f"   [{len(mine_ctx)} context call(s) for this speaker+venue]")
    say(f"\n  correction arithmetic wrong in {corr_bad}/300 rows")
    say(f"  {checked} rows where raw != corrected: raw counts found in that statement's prompts: {len(raw_hits)}; "
        f"in its speaker+venue context prompts (unexplained): {len(raw_hits_ctx)}")
    verdict("leakage correction applied and raw counts never shown", corr_bad == 0 and not raw_hits and not raw_hits_ctx,
            f"correction errors {corr_bad}; raw-count strings in prompts: {raw_hits + raw_hits_ctx or 'none'} "
            f"(searched every cached prompt for {checked} statements whose raw and corrected counts differ)")

    # ---------------------------------------------------------------- B4 label definitions
    header("B4. LABEL-DEFINITION BLOCK IDENTICAL ACROSS CONDITIONS (main-run prompts)")
    blocks = defaultdict(set)
    ptd = defaultdict(set)
    for c in main_calls + [c for c in calls if c["agent"] == "context_analyst" and c["ver"] != "v0"]:
        m = re.search(r"PolitiFact's six ratings, from least to most accurate:.*?do not default to the middle\.", c["system"], flags=re.S)
        if m:
            blocks[hashlib.sha256(m.group(0).encode()).hexdigest()[:12]].add(c["cond"])
        elif c["cond"] in ("B0", "B1", "B2", "P", "F_pre", "F_post", "A1_pre", "A1_post"):
            blocks["MISSING"].add(c["cond"])
        m = re.search(r'"p_true" is a number from 0 to 1:.*?\)\.', c["system"])
        if m:
            ptd[hashlib.sha256(m.group(0).encode()).hexdigest()[:12]].add(c["cond"])
    for h, conds in blocks.items():
        say(f"  label block sha256[:12]={h}: used by {sorted(conds)}")
    for h, conds in ptd.items():
        say(f"  p_true definition sha256[:12]={h}: used by {sorted(conds)}")
    verdict("label-definition block byte-identical in every label-producing condition",
            len(blocks) == 1 and "MISSING" not in blocks,
            f"{len(blocks)} distinct block(s); p_true definition: {len(ptd)} distinct version(s)")

    # ---------------------------------------------------------------- B5 voting
    header("B5. VOTING: recompute B2 majority from the stored samples")
    resp_by = {(c["sid"], c["si"]): str(json.loads(c["resp"]).get("label")).strip().lower()
               for c in main_calls if c["cond"] == "B2"}
    mism_store = sum(resp_by.get((sid, i)) != s["pred"] for sid, r in b2.items()
                     for i, s in enumerate(r["samples"]))
    say(f"  stored sample labels that differ from the raw cached responses: {mism_store}")

    def vote(labels):
        cnt = Counter(labels)
        top = max(cnt.values())
        tied = [l for l in cnt if cnt[l] == top]
        if len(tied) == 1:
            return tied[0], False
        return LABELS[median_low(sorted(IDX[l] for l in labels))], True
    res = {}
    for k, name in ((5, "B2_vote_meta_k5"), (12, "B2_vote_meta_kmatched")):
        p = preds[name].set_index("id")["pred"]
        bad, ties, tie_examples = 0, 0, []
        for sid, r in b2.items():
            lab, tie = vote([s["pred"] for s in r["samples"][:k]])
            ties += tie
            if tie and len(tie_examples) < 3:
                tie_examples.append((sid, [s["pred"] for s in r["samples"][:k]], lab))
            bad += lab != p[sid]
        res[k] = bad
        say(f"  k={k}: mismatches vs preds csv {bad}/300; ties {ties}")
        for sid, votes, lab in tie_examples:
            say(f"    tie example {sid}: {dict(Counter(votes))} -> median_low of all votes = {lab}")
    for sid, r in b2.items():
        for i, smpl in enumerate(r["samples"]):
            cached = [c for c in main_calls if c["cond"] == "B2" and c["sid"] == sid and c["si"] == i]
            if cached and isinstance(json.loads(cached[0]["resp"]).get("label"), bool):
                for k in (5, 12):
                    if i < k:
                        votes = [x["pred"] for j, x in enumerate(r["samples"][:k]) if j != i]
                        with_b, _ = vote([x["pred"] for x in r["samples"][:k]])
                        without, _ = vote(votes)
                        say(f"  boolean-label sample {sid} #{i}: k={k} vote with it {with_b!r}, "
                            f"dropping it {without!r}, gold {r['gold']!r}")
    same_votes = np.mean([len(set(s['pred'] for s in r['samples'][:12])) == 1 for r in b2.values()])
    say(f"  statements where all 12 samples agree: {same_votes:.0%} (low diversity at T=0.7 limits what voting can add)")
    verdict("B2 majority vote and tie-break reproduce", mism_store == 0 and res[5] == 0 and res[12] == 0,
            f"k=5 mismatches {res[5]}, k=12 mismatches {res[12]}, stored-vs-cache mismatches {mism_store}")

    # ---------------------------------------------------------------- B6 A2 vs F
    header("B6. A2 (judge before rebuttal) saw exactly F's upstream inputs")
    judge_rows = defaultdict(list)
    for c in main_calls:
        if c["cond"].startswith("F_"):
            judge_rows[c["sid"]].append(c)
    bad_prefix, bad_out, n_pairs, skip_single = 0, 0, 0, 0
    for sid, rec in full.items():
        rows = [c for c in judge_rows[sid] if c["si"] == 0]
        pre = [c for c in rows if c["cond"] == "F_pre"]
        post = [c for c in rows if c["cond"] == "F_post"]
        if rec["skip"]:
            skip_single += (len(pre) == 1 and not post)
            continue
        n_pairs += 1
        a, b = pre[0], post[0]
        split = lambda u: (u.split("Rebuttal round")[0], u.split("Context report on the speaker")[1])
        if a["system"] != b["system"] or split(a["user"]) != split(b["user"]):
            bad_prefix += 1
        if json.loads(a["resp"])["label"] != rec["outputs"]["judge_pre"]["label"] or \
           json.loads(b["resp"])["label"] != rec["outputs"]["judge_post"]["label"]:
            bad_out += 1
    a1_same = sum(all(a1[i]["outputs"][s] == full[i]["outputs"][s] for s in ("analyzer", "prosecutor", "defender"))
                  for i in full)
    say(f"  debated statements: {n_pairs}; pre/post judge prompts identical apart from the rebuttal section: "
        f"{n_pairs - bad_prefix}/{n_pairs}")
    say(f"  skipped statements with exactly one shared judge call (pre == post, same cache key): {skip_single}/"
        f"{sum(r['skip'] for r in full.values())}")
    say(f"  judge labels in FULL.jsonl equal the raw cached responses: {n_pairs - bad_out}/{n_pairs}")
    say(f"  A1 reused F's analyzer/prosecutor/defender outputs: {a1_same}/300")
    verdict("A2 and F share identical upstream inputs", bad_prefix == 0 and bad_out == 0,
            f"{bad_prefix} prompt mismatches, {bad_out} label mismatches across {n_pairs} debated statements")

    # ---------------------------------------------------------------- B7 prompt tuning provenance
    header("B7. NO TEST-SET PROMPT TUNING: prompt versions vs data, from cache timestamps")
    log = subprocess.run(["git", "log", "--format=%h %ad %s", "--date=iso", "--", "prompts/"],
                         cwd=ROOT, capture_output=True, text=True).stdout.strip()
    say("  git log -- prompts/:\n    " + log.replace("\n", "\n    "))
    say("  NOTE: git has only one prompt commit, because the repository was created after prompt development.")
    say("        Git therefore cannot show the timeline; the cache (every prompt + timestamp) can.")
    tl = defaultdict(lambda: {"test": 0, "valid": 0, "other": 0, "first": "9", "last": "0"})
    for c in calls:
        if c["agent"] in ("judge", "prosecutor", "baseline"):
            where = "test" if c["sid"] else ("valid" if c["stmt"] in valid_stmts else "other")
            t = tl[(c["agent"], c["ver"])]
            t[where] += 1
            t["first"] = min(t["first"], c["created"])
            t["last"] = max(t["last"], c["created"])
    for (agent, ver), t in sorted(tl.items(), key=lambda kv: kv[1]["first"]):
        say(f"  {agent:11s} prompt {ver:6s} test-sample calls {t['test']:5d}  valid calls {t['valid']:4d}  "
            f"other {t['other']:3d}   {t['first'][:19]} .. {t['last'][:19]}")
    tuned_on_test = [(a, v) for (a, v), t in tl.items() if v in ("v1", "v1/v2") and a == "judge" and t["test"]]
    v0_test = sum(t["test"] for (a, v), t in tl.items() if v == "v0")
    say(f"  v0 prompts were run on {v0_test} calls over test-sample statements: this is the 6-statement pilot "
        f"(required by the original plan) and it was what revealed the judge's half-true collapse.")
    first_v2_test = min(c["created"] for c in calls if c["sid"] and c["ver"] == "v2")
    last_valid = max(c["created"] for c in calls if c["stmt"] in valid_stmts)
    say(f"  last prompt-development call on valid: {last_valid[:19]}; first final-prompt call on test: {first_v2_test[:19]}")
    verdict("prompts tuned only on the validation split", not tuned_on_test and first_v2_test > last_valid,
            "intermediate prompt v1 never ran on test statements; the final prompts touched test only after the "
            "last valid run. Caveat: the decision to tune followed the v0 pilot on 6 test statements.")

    # ---------------------------------------------------------------- B8 P vs B0 (+ B2 matched)
    header("B8. MISSING COVERAGE: P_memorization vs B0 (and vs B2 k=12), paired tests")
    ids = preds["F_full"]["id"].tolist()
    al = {k: v.set_index("id").loc[ids].reset_index() for k, v in preds.items()}
    gold = al["F_full"]["gold"].tolist()
    gi = np.array([IDX[x] for x in gold])
    idx = np.random.default_rng(0).integers(0, len(ids), size=(B, len(ids)))
    bm = {k: boot_metrics(gi, np.array([IDX[x] for x in al[k]["pred"]]), idx)
          for k in ("P_memorization", "B0_single", "B2_vote_meta_kmatched")}
    for other in ("B0_single", "B2_vote_meta_kmatched"):
        pP = point_metrics(gold, al["P_memorization"]["pred"].tolist())
        pO = point_metrics(gold, al[other]["pred"].tolist())
        d6 = bm["P_memorization"]["f1_6"] - bm[other]["f1_6"]
        d2 = bm["P_memorization"]["f1_2"] - bm[other]["f1_2"]
        okP = np.array([a == g for a, g in zip(al["P_memorization"]["pred"], gold)])
        okO = np.array([a == g for a, g in zip(al[other]["pred"], gold)])
        bP = np.array([(a in TRUE_PRIMARY) == (g in TRUE_PRIMARY) for a, g in zip(al["P_memorization"]["pred"], gold)])
        bO = np.array([(a in TRUE_PRIMARY) == (g in TRUE_PRIMARY) for a, g in zip(al[other]["pred"], gold)])
        m6, nb, nc = mcnemar_exact(okP, okO)
        m2, _, _ = mcnemar_exact(bP, bO)
        lo6, hi6 = ci(d6)
        lo2, hi2 = ci(d2)
        say(f"  P_memorization minus {other}: 6-way macro-F1 {pP['f1_6'] - pO['f1_6']:+.3f} [{lo6:+.3f}, {hi6:+.3f}] "
            f"p_boot={boot_p(d6):.4f}; binary {pP['f1_2'] - pO['f1_2']:+.3f} [{lo2:+.3f}, {hi2:+.3f}] "
            f"p_boot={boot_p(d2):.4f}; McNemar 6-way p={m6:.4f} (P-only {nb} / other-only {nc}); binary p={m2:.4f}")
    agree = (al["P_memorization"]["pred"] == al["B0_single"]["pred"]).mean()
    say(f"  P and B0 give the identical 6-way label on {agree:.0%} of statements")
    verdict("P_memorization vs B0 now tested (unadjusted, exploratory)", True,
            "see numbers above; not part of the pre-planned Holm family")

    header("SUMMARY")
    for n, t, e in verdicts:
        say(f"  {t}  {n}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
