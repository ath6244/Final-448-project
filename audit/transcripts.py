"""Audit part C: 10 random F_full transcripts (seed 1), untruncated, for manual reading.

    python audit/transcripts.py      # writes audit/transcripts_sample.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]


def main():
    full = [json.loads(l) for l in open(ROOT / "results/raw/FULL.jsonl", encoding="utf-8")]
    sample = pd.read_csv(ROOT / "data/sample_300.csv", dtype=str, keep_default_na=False).set_index("id")
    b1 = pd.read_csv(ROOT / "results/preds_B1_single_meta.csv", dtype=str).set_index("id")["pred"]
    pick = sorted(np.random.default_rng(1).choice(len(full), 10, replace=False))
    out = ["# F_full transcript sample (10 random statements, numpy default_rng(1), untruncated)\n",
           "Positions in `results/raw/FULL.jsonl`: " + ", ".join(str(i) for i in pick) + "\n"]
    for n, i in enumerate(pick, 1):
        r = full[i]
        o = r["outputs"]
        s = sample.loc[r["id"]]
        hist = ", ".join(f"{l}: {s['hist_' + c]}" for l, c in
                         (("pants-fire", "pants_fire"), ("false", "false"), ("barely-true", "barely_true"),
                          ("half-true", "half_true"), ("mostly-true", "mostly_true")))
        jp, jq = o["judge_pre"], o["judge_post"]
        mark = lambda lab: "correct" if lab == r["gold"] else "wrong"
        out += [f"\n---\n\n## {n}. `{r['id']}`: gold **{r['gold']}**, F_full **{jq['label']}** ({mark(jq['label'])}), "
                f"B1 **{b1[r['id']]}** ({mark(b1[r['id']])})\n",
                f"> {s['statement']}\n",
                f"- Subject: {s['subject'] or '—'}; venue: {s['context'] or '—'}",
                f"- Speaker: {s['speaker']} ({s['job'] or 'job unknown'}, {s['state'] or 'state unknown'}, "
                f"{s['party']}); corrected history: {hist}; total {s['hist_total']}\n",
                "### Claim Analyzer",
                f"- Core claim: {o['analyzer']['core_claim']}",
                f"- Sub-claims: {'; '.join(o['analyzer']['sub_claims']) or '—'}",
                f"- Vague wording: {'; '.join(o['analyzer']['vague_wording']) or '—'}",
                f"- Evidence needed: {'; '.join(o['analyzer']['evidence_needed']) or '—'}\n"]
        for side in ("prosecutor", "defender"):
            a = o[side]
            out += [f"### {side.capitalize()} (honest p_true {a['p_true']:.2f}, {a['confidence']})",
                    f"*Honest assessment:* {a.get('honest_assessment') or '—'}\n",
                    a["argument"] + "\n",
                    "\n".join(f"- {k}" for k in a["key_points"]) + "\n"]
        c = o["context"]
        out += ["### Context Analyst",
                "Prior: " + ", ".join(f"{l} {c['prior'][l]:.2f}" for l in LABELS) + "\n",
                f"Notes: {c['notes']}\n",
                f"### Skip rule: {'SKIPPED' if r['skip'] else 'rebuttal held'}\n"]
        if not r["skip"]:
            for side in ("prosecutor", "defender"):
                b = o[f"rebuttal_{side}"]
                out += [f"### {side.capitalize()} rebuttal (p_true {o[side]['p_true']:.2f} → {b['p_true']:.2f}, "
                        f"{b['confidence']})",
                        f"*Honest assessment:* {b.get('honest_assessment') or '—'}\n", b["rebuttal"] + "\n"]
        for name, j in (("Judge BEFORE rebuttal (A2)", jp), ("Judge AFTER rebuttal (F_full)", jq)):
            if name.startswith("Judge AFTER") and r["skip"]:
                out.append("### Judge AFTER rebuttal (F_full)\nSame call as before (rebuttal skipped).\n")
                continue
            out += [f"### {name}: **{j['label']}** (p_true {j['p_true']:.2f}, sided with {j['more_convincing']})",
                    f"*Own assessment:* {j.get('own_assessment') or '—'}\n", j["rationale"] + "\n"]
    path = ROOT / "audit/transcripts_sample.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print("wrote", path, "positions", pick)


if __name__ == "__main__":
    main()
