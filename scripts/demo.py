"""Step-by-step courtroom demo on one statement (reuses the pipeline and the LLM cache).

  python scripts/demo.py --list-examples
  python scripts/demo.py --id 11443 --pause
  python scripts/demo.py --text "Says the state budget doubled in ten years." --speaker "Jane Doe" --party democrat
  python scripts/demo.py --id 11443 --offline       # refuse any call that is not already cached
"""
import argparse
import asyncio
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from rich.columns import Columns
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from fcc import agents as A
from fcc.config import DEFAULT_MODEL, HISTORY_COLS, LABELS, ROOT, binary
from fcc.data import HIST_PREFIX, correct_history, format_metadata, load_split, public_frame
from fcc.llm import CacheMiss, LLMClient
from fcc.pipeline import full_accounting, run_full

console = Console()
SUMMARY = ROOT / "results" / "summary.md"


# ---------------------------------------------------------------- inputs
def _norm_id(x: str) -> str:
    return x if x.endswith(".json") else f"{x}.json"


def find_row(liar_id: str) -> dict:
    """Prefer the evaluation sample (same row object as the main run -> cache hits)."""
    liar_id = _norm_id(liar_id)
    s = pd.read_csv(ROOT / "data" / "sample_300.csv", dtype=str, keep_default_na=False)
    hit = s[s["id"] == liar_id]
    if len(hit):
        return hit.iloc[0].to_dict()
    for split in ("test", "valid", "train"):
        df = public_frame(correct_history(load_split(split)))
        hit = df[df["id"] == liar_id]
        if len(hit):
            return {k: str(v) for k, v in hit.iloc[0].to_dict().items()}
    sys.exit(f"id {liar_id} not found in LIAR")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")


def custom_row(a) -> dict:
    """A statement not in LIAR. If the speaker is in LIAR, use their rating record as history:
    the new statement is not among those counts, so no leakage correction is needed."""
    row = {"id": "custom", "label": "", "statement": a.text, "subject": a.subject or "",
           "context": a.venue or "", "speaker": a.speaker or "", "job": a.job or "",
           "state": a.state or "", "party": a.party or ""}
    hist = {c: 0 for c in HISTORY_COLS}
    note = "no speaker given: empty history"
    if a.speaker:
        allrows = pd.concat([load_split(s) for s in ("train", "valid", "test")])
        mine = allrows[allrows["speaker"] == _slug(a.speaker)]
        if len(mine):
            vec = Counter(tuple(r) for r in mine[HISTORY_COLS].to_numpy().tolist()).most_common(1)[0][0]
            hist = dict(zip(HISTORY_COLS, vec))
            row["speaker"] = _slug(a.speaker)
            for k in ("job", "state", "party"):
                if not row[k]:
                    row[k] = mine.iloc[0][k]
            note = f"speaker found in LIAR ({len(mine)} rated statements): using their record"
        else:
            note = "speaker not in LIAR: empty history"
    for c in HISTORY_COLS:
        row[HIST_PREFIX + c] = hist[c]
    row[HIST_PREFIX + "total"] = sum(hist.values())
    return row, note


def example_ids() -> list:
    """(title, id) pairs from the example-transcript section of results/summary.md."""
    if not SUMMARY.exists():
        sys.exit("results/summary.md not found; run scripts/evaluate.py first")
    out, title = [], None
    for line in SUMMARY.read_text(encoding="utf-8").splitlines():
        m = re.match(r"#### (.+)", line)
        if m:
            title = m.group(1).strip()
        m = re.match(r"- \*\*id\*\* (\S+)", line)
        if m and title:
            out.append((title, m.group(1)))
            title = None
    return out


# ---------------------------------------------------------------- display helpers
def usage_line(u) -> Text:
    if not u:
        return Text("")
    src = "cached" if u.get("cached") else "live API call"
    return Text(f"{u['in_tok']} in / {u['out_tok']} out tokens · ${u['cost']:.5f} · "
                f"{u['latency']:.1f}s · {src}", style="dim")


def p_bar(p: float, width=20) -> str:
    n = round(p * width)
    return "█" * n + "░" * (width - n)


class Stepper:
    def __init__(self, pause: bool):
        self.pause, self.n = pause, 0

    def show(self, title, body, usage=None, style="cyan"):
        self.n += 1
        parts = [body] + ([usage_line(usage)] if usage else [])
        console.print(Panel(Group(*parts), title=f"[bold]Step {self.n}: {title}", border_style=style,
                            title_align="left"))
        if self.pause:
            console.input("[dim]  press Enter for the next step…[/dim]")


def advocate_panel(name, o, u, style):
    t = Text()
    t.append("Honest assessment: ", style="bold")
    t.append(f"{o.get('honest_assessment') or '—'}\n")
    t.append(f"honest p_true {o['p_true']:.2f} {p_bar(o['p_true'])}  confidence: {o['confidence']}\n\n",
             style="bold")
    t.append(o["argument"] + "\n")
    for k in o["key_points"]:
        t.append(f" • {k}\n")
    return Panel(Group(t, usage_line(u)), title=name, border_style=style)


def judge_body(j):
    t = Text()
    t.append(f"label: {j['label']}", style="bold magenta")
    t.append(f"   p_true {j['p_true']:.2f}   found more convincing: {j['more_convincing']}\n\n")
    if j.get("own_assessment"):
        t.append("Own assessment: ", style="bold")
        t.append(j["own_assessment"] + "\n")
    t.append("Rationale: ", style="bold")
    t.append(j["rationale"] or "—")
    return t


# ---------------------------------------------------------------- demo
async def run(client, row, history_note, pause):
    console.rule("[bold]Fact-Check Courtroom")
    console.print("[dim]Running the pipeline (cached steps return instantly)…[/dim]")
    rec, b1 = await asyncio.gather(run_full(client, row, True), A.baseline(client, row, True))
    o, u = rec["outputs"], rec["usage"]
    st = Stepper(pause)

    head = Text()
    head.append(f"“{row['statement']}”\n\n", style="bold")
    head.append(f"Subject: {row['subject'] or 'unknown'}    Venue: {row['context'] or 'unknown'}\n\n")
    head.append("Metadata shown to the Context Analyst and to B1 (leakage-corrected history):\n", style="dim")
    head.append(format_metadata(row))
    if history_note:
        head.append(f"\n({history_note})", style="dim")
    st.show(f"Statement {row['id']}", head, style="white")

    an = o["analyzer"]
    t = Text()
    t.append("Core claim: ", style="bold"); t.append(an["core_claim"] + "\n")
    for key, lab in (("sub_claims", "Checkable sub-claims"), ("vague_wording", "Vague / hedged wording"),
                     ("evidence_needed", "Evidence that would settle it")):
        t.append(f"{lab}:\n", style="bold")
        for x in an[key] or ["none"]:
            t.append(f" • {x}\n")
    st.show("Claim Analyzer (does not judge truth)", t, u["analyzer"], "blue")

    st.show("Opening arguments (assigned sides; honest belief reported separately)",
            Columns([advocate_panel("Prosecutor (argues false/misleading)", o["prosecutor"],
                                    u["prosecutor"], "red"),
                     advocate_panel("Defender (argues accurate)", o["defender"], u["defender"], "green")],
                    equal=True, expand=True), style="yellow")

    ctx = o["context"]
    tb = Table(show_header=True, header_style="bold", box=None)
    tb.add_column("rating"); tb.add_column("prior", justify="right"); tb.add_column("")
    for l in LABELS:
        tb.add_row(l, f"{ctx['prior'][l]:.2f}", p_bar(ctx["prior"][l]))
    st.show("Context Analyst (metadata only, never sees the arguments)",
            Group(tb, Text(f"\nNotes: {ctx['notes']}")), u["context"], "green4")

    pp, pd_ = o["prosecutor"], o["defender"]
    same = (pp["p_true"] > 0.5 and pd_["p_true"] > 0.5) or (pp["p_true"] < 0.5 and pd_["p_true"] < 0.5)
    diff = abs(pp["p_true"] - pd_["p_true"])
    both_high = pp["confidence"] == "high" and pd_["confidence"] == "high"
    tick = lambda b: "[green]yes[/green]" if b else "[red]no[/red]"
    sk = Table(box=None, show_header=False)
    sk.add_row("honest p_true", f"prosecutor {pp['p_true']:.2f}  vs  defender {pd_['p_true']:.2f}")
    sk.add_row("same side of 0.5?", tick(same))
    sk.add_row(f"|difference| = {diff:.2f} ≤ 0.15?", tick(diff <= 0.15 + 1e-9))
    sk.add_row(f"both confident ('high')?  ({pp['confidence']} / {pd_['confidence']})", tick(both_high))
    verdict = "SKIP rebuttal: the two sides already agree" if rec["skip"] else "HOLD rebuttal round"
    st.show("Skip rule", Group(sk, Text(f"\n→ {verdict}", style="bold")), style="yellow")

    if not rec["skip"]:
        cols = []
        for side, style in (("prosecutor", "red"), ("defender", "green")):
            r = o[f"rebuttal_{side}"]
            t = Text()
            t.append(f"honest p_true {o[side]['p_true']:.2f} → {r['p_true']:.2f}  ({r['confidence']})\n\n",
                     style="bold")
            t.append(r["rebuttal"])
            cols.append(Panel(Group(t, usage_line(u[f"rebuttal_{side}"])), title=f"{side.capitalize()} rebuttal",
                              border_style=style))
        st.show("Rebuttal round (one reply each, after reading the other side and the context report)",
                Columns(cols, equal=True, expand=True), style="yellow")

    st.show("Judge BEFORE rebuttal (= A2_no_rebuttal ablation)", judge_body(o["judge_pre"]),
            u["judge_pre"], "magenta")
    if rec["skip"]:
        st.show("Judge AFTER rebuttal (= F_full)", Text("Rebuttal skipped: identical inputs, same verdict."),
                style="magenta")
    else:
        st.show("Judge AFTER rebuttal (= F_full)", judge_body(o["judge_post"]), u["judge_post"], "magenta")

    gold = row["label"]
    acc = full_accounting(rec, "post")
    vt = Table(show_header=True, header_style="bold")
    for c in ("system", "label", "p_true", "tokens", "$"):
        vt.add_column(c)
    mark = lambda lab: "" if not gold else (" ✓" if lab == gold else
                                           (" (binary ✓)" if binary(lab) == binary(gold) else " ✗"))
    vt.add_row("F_full (courtroom)", o["judge_post"]["label"] + mark(o["judge_post"]["label"]),
               f"{o['judge_post']['p_true']:.2f}", f"{acc['in_tok'] + acc['out_tok']}", f"{acc['cost']:.5f}")
    vt.add_row("B1 (one call, same metadata)", b1.out["label"] + mark(b1.out["label"]),
               f"{b1.out['p_true']:.2f}", f"{b1.in_tok + b1.out_tok}", f"{b1.cost:.5f}")
    g = Text(f"PolitiFact gold label: {gold}", style="bold green") if gold else \
        Text("No gold label (statement not in LIAR).", style="bold")
    st.show("Verdict", Group(g, Text(""), vt), style="bold white")
    console.print(f"[dim]API calls this demo: {client.n_fresh} live (${client.spent:.5f}), "
                  f"{client.n_cached} served from cache.[/dim]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--id", help="LIAR statement id, e.g. 11443 or 11443.json")
    g.add_argument("--text", help="a new statement not in LIAR (no gold label)")
    g.add_argument("--list-examples", action="store_true")
    ap.add_argument("--speaker"); ap.add_argument("--party"); ap.add_argument("--job")
    ap.add_argument("--state"); ap.add_argument("--subject"); ap.add_argument("--venue")
    ap.add_argument("--pause", action="store_true", help="wait for Enter between steps")
    ap.add_argument("--offline", action="store_true", help="fail instead of calling the API on a cache miss")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--max-usd", type=float, default=1.0)
    a = ap.parse_args()

    if a.list_examples:
        sample = pd.read_csv(ROOT / "data" / "sample_300.csv", dtype=str, keep_default_na=False).set_index("id")
        tb = Table(title="Example statements (from results/summary.md)")
        for c in ("example", "id", "gold", "statement"):
            tb.add_column(c)
        for title, i in example_ids():
            r = sample.loc[i] if i in sample.index else None
            tb.add_row(title, i.replace(".json", ""), r["label"] if r is not None else "?",
                       (r["statement"][:70] + "…") if r is not None else "")
        console.print(tb)
        return

    row, note = (find_row(a.id), None) if a.id else custom_row(a)
    client = LLMClient(model=a.model, base_url=a.base_url, max_usd=a.max_usd, offline=a.offline)
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        asyncio.run(run(client, row, note, a.pause))
    except CacheMiss as e:
        console.print(f"[red]{e}. Run once without --offline (with network) to cache it.[/red]")
        sys.exit(3)


if __name__ == "__main__":
    main()
