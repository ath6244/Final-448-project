"""Evaluate a run: metrics + bootstrap CIs, paired tests vs F_full, debate dynamics, calibration,
per-statement CSVs, figures, results summary.

  python scripts/evaluate.py --run-name main
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from fcc import figures as FIG
from fcc import metrics as M
from fcc.config import CACHE_DIR, LABELS, ROOT, binary
from fcc.paths import run_dirs
from fcc.pipeline import full_accounting, majority_vote

COLS = ["id", "gold", "pred", "p_true", "in_tok", "out_tok", "tokens", "cost", "latency", "json_fail"]


def load(raw_dir, name):
    f = raw_dir / f"{name}.jsonl"
    if not f.exists():
        return None
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def frame(recs):
    df = pd.DataFrame(recs)
    df["tokens"] = df["in_tok"] + df["out_tok"]
    return df[COLS]


def vote_frame(b2, k):
    rows = []
    for r in b2:
        s = r["samples"][:k]
        rows.append({"id": r["id"], "gold": r["gold"], "pred": majority_vote([x["pred"] for x in s]),
                     "p_true": float(np.mean([x["p_true"] for x in s])),
                     "in_tok": sum(x["in_tok"] for x in s), "out_tok": sum(x["out_tok"] for x in s),
                     "cost": sum(x["cost"] for x in s), "latency": max(x["latency"] for x in s),
                     "json_fail": sum(x["json_fail"] for x in s)})
    return frame(rows)


def build_conditions(raw_dir):
    conds, info = {}, {}
    full, a1 = load(raw_dir, "FULL"), load(raw_dir, "A1")
    simple = {"B0_single": "B0", "B1_single_meta": "B1", "P_memorization": "PMEM"}
    for cname, f in simple.items():
        r = load(raw_dir, f)
        if r:
            conds[cname] = frame(r)
    b2 = load(raw_dir, "B2")
    if full:
        conds["F_full"] = frame([full_accounting(r, "post") for r in full])
        conds["A2_no_rebuttal"] = frame([full_accounting(r, "pre") for r in full])
    if a1:
        conds["A1_no_context"] = frame([full_accounting(r, "post") for r in a1])
    if b2:
        kmax = min(len(r["samples"]) for r in b2)
        conds["B2_vote_meta_k5"] = vote_frame(b2, min(5, kmax))
        if full:
            target = conds["F_full"]["tokens"].mean()
            mean_tok = {k: vote_frame(b2, k)["tokens"].mean() for k in range(1, kmax + 1)}
            k = min(mean_tok, key=lambda k: abs(mean_tok[k] - target))
            info.update(matched_k=k, k_available=kmax, b2_tokens_at_k=mean_tok[k], full_tokens=target,
                        # capped only if one more sample would have been a closer match
                        k_capped=(k == kmax and target - mean_tok[kmax] > mean_tok[1] / 2))
            conds["B2_vote_meta_kmatched"] = vote_frame(b2, k)
    order = ["B0_single", "B1_single_meta", "B2_vote_meta_k5", "B2_vote_meta_kmatched", "F_full",
             "A1_no_context", "A2_no_rebuttal", "P_memorization"]
    conds = {c: conds[c] for c in order if c in conds}
    ids = conds["F_full"]["id"].tolist()
    for c, d in conds.items():  # align every condition to the same statement order (paired tests)
        assert sorted(d["id"]) == sorted(ids), f"{c} does not cover the same statements"
        conds[c] = d.set_index("id").loc[ids].reset_index()
    return conds, info, full, a1


def fmt_ci(v, c, d=3):
    return f"{v:.{d}f} [{c[0]:.{d}f}, {c[1]:.{d}f}]"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def flip_type(pre_ok, post_ok, changed):
    if not changed:
        return "unchanged"
    if not pre_ok and post_ok:
        return "wrong->right"
    if pre_ok and not post_ok:
        return "right->wrong"
    return "wrong->wrong"


def debate_dynamics(full):
    n = len(full)
    skip = [r["skip"] for r in full]
    f6, f2, side_post, side_truth_post, side_truth_pre = {}, {}, {}, 0, 0
    gap_before, gap_after, same_before, same_after = [], [], [], []
    for r in full:
        o, g = r["outputs"], r["gold"]
        pre, post = o["judge_pre"]["label"], o["judge_post"]["label"]
        t = flip_type(pre == g, post == g, pre != post)
        f6[t] = f6.get(t, 0) + 1
        gb = binary(g)
        t2 = flip_type(binary(pre) == gb, binary(post) == gb, binary(pre) != binary(post))
        f2[t2] = f2.get(t2, 0) + 1
        mc = o["judge_post"]["more_convincing"]
        side_post[mc] = side_post.get(mc, 0) + 1
        truth = "defender" if gb else "prosecutor"
        side_truth_post += mc == truth
        side_truth_pre += o["judge_pre"]["more_convincing"] == truth
        if not r["skip"]:
            pp, pd_ = o["prosecutor"]["p_true"], o["defender"]["p_true"]
            rp, rd = o["rebuttal_prosecutor"]["p_true"], o["rebuttal_defender"]["p_true"]
            gap_before.append(abs(pp - pd_))
            gap_after.append(abs(rp - rd))
            same_before.append((pp > 0.5) == (pd_ > 0.5))
            same_after.append((rp > 0.5) == (rd > 0.5))
    return {"n": n, "skip_rate": float(np.mean(skip)), "n_skipped": int(sum(skip)),
            "flips6": f6, "flips2": f2, "sides_post": side_post,
            "sides_truth_post": side_truth_post / n, "sides_truth_pre": side_truth_pre / n,
            "n_debated": len(gap_before),
            "gap_before": float(np.mean(gap_before)) if gap_before else np.nan,
            "gap_after": float(np.mean(gap_after)) if gap_after else np.nan,
            "same_side_before": float(np.mean(same_before)) if same_before else np.nan,
            "same_side_after": float(np.mean(same_after)) if same_after else np.nan}


def clip(s, n):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 3] + "..."


def transcript(r, title):
    o = r["outputs"]
    L = [f"#### {title}", f"- **id** {r['id']} — **gold:** `{r['gold']}` — judge pre: "
         f"`{o['judge_pre']['label']}` → post: `{o['judge_post']['label']}` "
         f"(rebuttal {'skipped' if r['skip'] else 'held'})"]
    L.append(f"- **Core claim:** {clip(o['analyzer']['core_claim'], 250)}")
    for side in ("prosecutor", "defender"):
        a = o[side]
        L.append(f"- **{side.capitalize()}** (honest p_true={a['p_true']:.2f}, {a['confidence']}): "
                 f"{clip(a['argument'], 350)}")
    if o.get("context"):
        L.append(f"- **Context notes:** {clip(o['context']['notes'], 200)}")
    if not r["skip"]:
        for side in ("prosecutor", "defender"):
            b = o[f"rebuttal_{side}"]
            L.append(f"- **{side.capitalize()} rebuttal** (p_true→{b['p_true']:.2f}): {clip(b['rebuttal'], 250)}")
    for j in ("judge_pre", "judge_post"):
        if j == "judge_post" and r["skip"]:
            break
        jj = o[j]
        L.append(f"- **{j}** `{jj['label']}` p_true={jj['p_true']:.2f}, sided with {jj['more_convincing']}: "
                 f"{clip(jj['rationale'], 350)}")
    return "\n".join(L)


def pick_examples(full):
    fixed = [r for r in full if r["outputs"]["judge_pre"]["label"] != r["gold"]
             and r["outputs"]["judge_post"]["label"] == r["gold"]]
    broke = [r for r in full if r["outputs"]["judge_pre"]["label"] == r["gold"]
             and r["outputs"]["judge_post"]["label"] != r["gold"]]
    conf = sorted([r for r in full if r["outputs"]["judge_post"]["label"] == r["gold"]],
                  key=lambda r: -abs(r["outputs"]["judge_post"]["p_true"] - 0.5))
    ex = []
    ex.append(transcript(fixed[0], "Rebuttal fixed the answer") if fixed
              else "#### Rebuttal fixed the answer\n(no such case in this run)")
    ex.append(transcript(broke[0], "Rebuttal broke the answer") if broke
              else "#### Rebuttal broke the answer\n(no such case in this run)")
    ex.append(transcript(conf[0], "Confident correct case") if conf
              else "#### Confident correct case\n(no such case in this run)")
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()
    res_dir, fig_dir = run_dirs(a.run_name)
    fig_dir.mkdir(parents=True, exist_ok=True)
    conds, info, full, a1 = build_conditions(res_dir / "raw")
    n = len(conds["F_full"])
    gold = M.to_idx(conds["F_full"]["gold"])
    idx = M.bootstrap_indices(n, a.n_boot, seed=0)

    for c, d in conds.items():
        d.to_csv(res_dir / f"preds_{c}.csv", index=False)

    # ---- per-condition metrics with bootstrap CIs
    point, boot = {}, {}
    for c, d in conds.items():
        p = M.to_idx(d["pred"])
        point[c] = M.all_metrics(gold, p)
        boot[c] = M.bootstrap_metrics(gold, p, idx)
        print(f"bootstrapped {c}")
    rows = []
    for c, d in conds.items():
        pt, bs = point[c], boot[c]
        rows.append({"condition": c,
                     "acc 6-way": fmt_ci(pt["acc6"], M.ci(bs["acc6"])),
                     "macro-F1 6-way": fmt_ci(pt["f1_6"], M.ci(bs["f1_6"])),
                     "macro-F1 binary": fmt_ci(pt["f1_2"], M.ci(bs["f1_2"])),
                     "macro-F1 binary-sens": fmt_ci(pt["f1_2s"], M.ci(bs["f1_2s"])),
                     "acc binary": f"{pt['acc2']:.3f}",
                     "ordinal MAE": fmt_ci(pt["mae"], M.ci(bs["mae"])),
                     "QWK": fmt_ci(pt["qwk"], M.ci(bs["qwk"]))})
    perf_tbl = pd.DataFrame(rows)
    cost_tbl = pd.DataFrame([{"condition": c, "in tok/stmt": f"{d['in_tok'].mean():.0f}",
                              "out tok/stmt": f"{d['out_tok'].mean():.0f}",
                              "total tok/stmt": f"{d['tokens'].mean():.0f}",
                              "$ / stmt": f"{d['cost'].mean():.6f}",
                              "latency s (critical path)": f"{d['latency'].mean():.2f}",
                              "JSON fallbacks": int(d["json_fail"].sum())} for c, d in conds.items()])

    # ---- paired comparisons vs F_full
    others = [c for c in conds if c != "F_full"]
    cmp = []
    fF = M.to_idx(conds["F_full"]["pred"])
    for c in others:
        pc = M.to_idx(conds[c]["pred"])
        d6 = boot["F_full"]["f1_6"] - boot[c]["f1_6"]
        d2 = boot["F_full"]["f1_2"] - boot[c]["f1_2"]
        mc6, b6, c6 = M.mcnemar_exact(fF == gold, pc == gold)
        gb = np.array([binary(l) for l in conds["F_full"]["gold"]])
        fb = np.array([binary(l) for l in conds["F_full"]["pred"]])
        cb = np.array([binary(l) for l in conds[c]["pred"]])
        mc2, _, _ = M.mcnemar_exact(fb == gb, cb == gb)
        cmp.append({"vs": c, "dF1_6": point["F_full"]["f1_6"] - point[c]["f1_6"], "ci6": M.ci(d6),
                    "p_boot6": M.paired_bootstrap_p(d6),
                    "dF1_2": point["F_full"]["f1_2"] - point[c]["f1_2"], "ci2": M.ci(d2),
                    "p_boot2": M.paired_bootstrap_p(d2), "p_mcn6": mc6, "disc6": f"{b6}/{c6}",
                    "p_mcn2": mc2})
    cmp = pd.DataFrame(cmp)
    for col in ("p_boot6", "p_boot2", "p_mcn6", "p_mcn2"):
        cmp[col + "_holm"] = M.holm(cmp[col])
    cmp_tbl = pd.DataFrame({
        "F_full vs": cmp["vs"],
        "Δ macro-F1 6-way [95% CI]": [fmt_ci(v, c) for v, c in zip(cmp["dF1_6"], cmp["ci6"])],
        "p boot (Holm)": [f"{p:.4f} ({h:.4f})" for p, h in zip(cmp["p_boot6"], cmp["p_boot6_holm"])],
        "Δ macro-F1 binary [95% CI]": [fmt_ci(v, c) for v, c in zip(cmp["dF1_2"], cmp["ci2"])],
        "p boot (Holm) ": [f"{p:.4f} ({h:.4f})" for p, h in zip(cmp["p_boot2"], cmp["p_boot2_holm"])],
        "McNemar 6-way acc p (Holm); F-only/other-only correct":
            [f"{p:.4f} ({h:.4f}); {d}" for p, h, d in zip(cmp["p_mcn6"], cmp["p_mcn6_holm"], cmp["disc6"])],
        "McNemar binary acc p (Holm)": [f"{p:.4f} ({h:.4f})" for p, h in zip(cmp["p_mcn2"], cmp["p_mcn2_holm"])],
    })
    sig_lines = []
    for _, r in cmp.iterrows():
        tests = {"6-way macro-F1": r["p_boot6_holm"], "binary macro-F1": r["p_boot2_holm"],
                 "6-way accuracy": r["p_mcn6_holm"], "binary accuracy": r["p_mcn2_holm"]}
        sig = [k for k, v in tests.items() if v < 0.05]
        ns = [k for k, v in tests.items() if not v < 0.05]
        direction = "F_full better" if r["dF1_6"] > 0 else "F_full worse"
        sig_lines.append(f"- **F_full vs {r['vs']}** (6-way ΔF1 = {r['dF1_6']:+.3f}, {direction}): "
                         + (f"significant after Holm on {', '.join(sig)}; " if sig else "")
                         + (f"**NOT significant** on {', '.join(ns)}." if ns else "significant on all tests."))

    # ---- calibration
    cal_rows = []
    for c in ["F_full", "B1_single_meta", "A2_no_rebuttal", "B2_vote_meta_kmatched", "A1_no_context"]:
        if c in conds:
            d = conds[c]
            y = np.array([binary(l) for l in d["gold"]])
            cal_rows.append({"condition": c, "ECE (10 bins, binary p_true)": f"{M.ece(d['p_true'].astype(float), y):.3f}",
                             "mean p_true": f"{d['p_true'].astype(float).mean():.3f}",
                             "share gold TRUE": f"{y.mean():.3f}"})
    cal_tbl = pd.DataFrame(cal_rows)

    # ---- debate dynamics
    dyn = debate_dynamics(full)
    dyn_a1 = debate_dynamics(a1) if a1 else None

    # ---- figures
    names = list(conds)
    FIG.architecture(fig_dir / "architecture.png")
    FIG.main_results(fig_dir / "main_results.png", names,
                     [point[c]["f1_6"] for c in names], [M.ci(boot[c]["f1_6"]) for c in names],
                     [point[c]["f1_2"] for c in names], [M.ci(boot[c]["f1_2"]) for c in names])
    FIG.cost_vs_perf(fig_dir / "cost_vs_performance.png", names,
                     [max(conds[c]["cost"].mean(), 1e-7) for c in names], [point[c]["f1_6"] for c in names])
    FIG.confusion(fig_dir / "confusion_full.png",
                  M.confusion(gold, M.to_idx(conds["F_full"]["pred"]), 6), "F_full (row-normalized)")
    if "B1_single_meta" in conds:
        FIG.confusion(fig_dir / "confusion_b1.png",
                      M.confusion(gold, M.to_idx(conds["B1_single_meta"]["pred"]), 6),
                      "B1_single_meta (row-normalized)")
    FIG.rebuttal_flips(fig_dir / "rebuttal_flips.png", dyn["flips6"], dyn["flips2"])

    # ---- summary
    model = "mock" if a.run_name == "dryrun" else None
    cache_file = CACHE_DIR / ("mock.sqlite" if a.run_name == "dryrun" else "llm_cache.sqlite")
    spend, ncalls = (np.nan, 0)
    if cache_file.exists():
        import sqlite3
        con = sqlite3.connect(str(cache_file))
        row = con.execute("SELECT model, COALESCE(SUM(cost),0), COUNT(*) FROM calls GROUP BY model "
                          "ORDER BY COUNT(*) DESC").fetchone()
        if row:
            model, spend, ncalls = row
    gold_counts = conds["F_full"]["gold"].value_counts().reindex(LABELS, fill_value=0).to_dict()

    def flips_line(f):
        return ", ".join(f"{k}: {f.get(k, 0)}" for k in ["unchanged", "wrong->right", "right->wrong", "wrong->wrong"])

    S = []
    S.append(f"# Fact-Check Courtroom — results ({a.run_name})\n")
    S.append(f"- **Model:** `{model}`  \n- **Date:** {date.today().isoformat()}  \n"
             f"- **Sample:** {n} LIAR test statements, gold counts {gold_counts} (seed 42)  \n"
             f"- **Total API spend (all calls ever made into this cache, incl. pilots):** "
             f"${spend:.4f} over {ncalls} calls  \n"
             f"- **Bootstrap:** {a.n_boot} resamples, seed 0; paired tests vs F_full, Holm-corrected "
             f"within each test family ({len(others)} comparisons).")
    if info:
        S.append(f"- **Token-matched k for B2:** k = **{info['matched_k']}** "
                 f"(B2 mean tokens/stmt {info['b2_tokens_at_k']:.0f} vs F_full {info['full_tokens']:.0f}; "
                 f"k available up to {info['k_available']})"
                 + (" — **capped: F_full uses more tokens than k_max samples**" if info["k_capped"] else ""))
    S.append("- Speaker credit history is leakage-corrected everywhere (see `results/leakage_check.txt`). "
             "B1/B2 receive exactly the metadata text the Context Analyst receives.\n")
    S.append("## Performance (point estimate [95% bootstrap CI])\n")
    S.append(md_table(perf_tbl))
    S.append("\n## Cost and reliability (per statement; cached calls counted at original token cost)\n")
    S.append(md_table(cost_tbl))
    S.append("\n## Paired comparisons: F_full minus other condition\n")
    S.append("Δ > 0 means F_full is better. p boot = two-sided paired bootstrap on the macro-F1 difference; "
             "McNemar = exact test on per-statement correctness. Holm-adjusted p in parentheses.\n")
    S.append(md_table(cmp_tbl))
    S.append("\n### Significance in plain words (α = 0.05, Holm-adjusted)\n")
    S.extend(sig_lines)
    S.append("\n## Debate dynamics (F_full run)\n")
    S.append(f"- Rebuttal skip rate: **{dyn['skip_rate']:.1%}** ({dyn['n_skipped']}/{dyn['n']})"
             + (f"; A1 (no context) skip rate: {dyn_a1['skip_rate']:.1%}" if dyn_a1 else ""))
    S.append(f"- Judge flips pre→post rebuttal, 6-way label: {flips_line(dyn['flips6'])}")
    S.append(f"- Judge flips pre→post rebuttal, binary label: {flips_line(dyn['flips2'])}")
    S.append(f"- Judge (post) found more convincing: {dyn['sides_post']}; sided with the truth-aligned "
             f"side (defender if gold is TRUE-binary, else prosecutor): post {dyn['sides_truth_post']:.1%}, "
             f"pre {dyn['sides_truth_pre']:.1%}")
    S.append(f"- Prosecutor/defender honest p_true on the {dyn['n_debated']} debated statements: mean |gap| "
             f"before {dyn['gap_before']:.3f} → after {dyn['gap_after']:.3f}; same side of 0.5 before "
             f"{dyn['same_side_before']:.1%} → after {dyn['same_side_after']:.1%}")
    S.append("\n## Calibration (binary p_true = P(half-true or better))\n")
    S.append(md_table(cal_tbl))
    S.append("\n## Example transcripts (truncated)\n")
    S.extend(pick_examples(full))
    S.append("\n## Figures\n")
    for f in ["architecture", "main_results", "cost_vs_performance", "confusion_full", "confusion_b1",
              "rebuttal_flips"]:
        S.append(f"- `{(fig_dir / (f + '.png')).relative_to(ROOT).as_posix()}`")
    (res_dir / "summary.md").write_text("\n".join(S) + "\n", encoding="utf-8")
    print(f"wrote {res_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
