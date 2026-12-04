"""Simplest courtroom demo: one line per agent, then the verdict.

  python factcheck.py                                  # asks for a statement (and optional speaker / party)
  python factcheck.py "Some statement to check."
  python factcheck.py "Some statement." --speaker "Donald Trump" --party republican
  python factcheck.py --id 11443                       # a LIAR statement; also prints PolitiFact's rating

Reuses the project pipeline (fcc.pipeline.run_full) and the LLM cache, so repeated statements are free.
"""
import argparse
import asyncio
import logging
import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rich.console import Console  # noqa: E402

from demo import custom_row, find_row  # noqa: E402  (row building shared with scripts/demo.py)
from fcc.config import LABELS  # noqa: E402
from fcc.llm import LLMClient, SpendCapExceeded  # noqa: E402
from fcc.pipeline import full_accounting, run_full  # noqa: E402

console = Console(highlight=False)
# When one agent call fails, sibling tasks fail too and asyncio would log their tracebacks at shutdown;
# we already print one friendly line, so keep asyncio's own error log quiet in this demo.
logging.getLogger("asyncio").setLevel(logging.CRITICAL)


def one_line(text, width=90):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 3].rstrip() + "..."


def first_sentence(text):
    text = " ".join(str(text).split())
    return re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0] if text else "(no rationale)"


def pct(p):
    return f"{p * 100:.0f}%"


def show(row, rec, client):
    o, u = rec["outputs"], rec["usage"]
    line = lambda name, text, style: console.print(f"[bold {style}]{name:<16}[/] {text}")

    line("Claim Analyzer:", one_line(o["analyzer"]["core_claim"], max(40, min(90, console.width - 18))), "blue")
    line("Prosecutor:", f"argues FALSE/misleading - honest p_true {pct(o['prosecutor']['p_true'])}", "red")
    line("Defender:", f"argues ACCURATE - honest p_true {pct(o['defender']['p_true'])}", "green")
    if int(row.get("hist_total", 0) or 0) == 0:
        line("Context Analyst:", "no speaker record", "cyan")
    else:
        prior = o["context"]["prior"]
        top = max(LABELS, key=lambda l: prior[l])
        line("Context Analyst:", f"speaker's record suggests {top} ({pct(prior[top])})", "cyan")
    if rec["skip"]:
        line("Rebuttal:", "skipped - both sides already agree", "yellow")
    else:
        rp, rd = o["rebuttal_prosecutor"], o["rebuttal_defender"]
        line("Rebuttal:", f"held - prosecutor {pct(o['prosecutor']['p_true'])} -> {pct(rp['p_true'])}, "
                          f"defender {pct(o['defender']['p_true'])} -> {pct(rd['p_true'])}", "yellow")

    console.print("-" * 60, style="dim")
    j = o["judge_post"]
    console.print(f"[bold magenta]VERDICT:[/] [bold]{j['label']}[/] (p_true {pct(j['p_true'])})")
    console.print(f"[bold]Why:[/] {first_sentence(j['rationale'])}")
    if row.get("label"):
        console.print(f"[bold]PolitiFact said:[/] {row['label']}")
    # Count exactly what F_full reports (fcc.pipeline.full_accounting): every stage except the
    # judge-before-rebuttal call, which only exists for the no-rebuttal (A2) comparison.
    acc = full_accounting(rec, "post")
    counted = [x for k, x in u.items() if x and k != "judge_pre"]
    fresh = [x for x in counted if not x.get("cached")]
    cache_note = "all from cache, $0 spent now" if not fresh else \
        f"{len(counted) - len(fresh)} from cache, ${sum(x['cost'] for x in fresh):.5f} spent now"
    extra = "" if rec["skip"] else " (+1 extra judge call for the no-rebuttal comparison, not counted)"
    console.print(f"[dim]Cost: ${acc['cost']:.5f}, {acc['in_tok'] + acc['out_tok']:,} tokens, "
                  f"{len(counted)} calls ({cache_note}){extra}[/]")


def friendly_error(e):
    """One readable line, never a traceback and never the key."""
    try:
        from openai import (APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError)
    except ImportError:  # pragma: no cover
        APIConnectionError = APITimeoutError = AuthenticationError = RateLimitError = ()
    if isinstance(e, (APIConnectionError, APITimeoutError)):
        return "Could not reach the OpenAI API. Check your internet connection and try again."
    if isinstance(e, AuthenticationError):
        return "The OpenAI API rejected the key in .env. Check OPENAI_API_KEY."
    if isinstance(e, RateLimitError):
        return "The OpenAI API is rate-limiting or out of credit right now. Try again in a minute."
    if isinstance(e, SpendCapExceeded):
        return "Stopped: this run hit the safety spend cap."
    if "OPENAI_API_KEY" in str(e):
        return "No API key found. Put OPENAI_API_KEY=... in a .env file next to factcheck.py."
    return f"Something went wrong ({type(e).__name__}). Try again, or run scripts/demo.py for details."


def main():
    ap = argparse.ArgumentParser(description="Fact-check one statement with the multi-agent courtroom.")
    ap.add_argument("statement", nargs="?", help="the statement to check (asked for if omitted)")
    ap.add_argument("--id", help="LIAR statement id, e.g. 11443 (also prints PolitiFact's rating)")
    ap.add_argument("--speaker")
    ap.add_argument("--party")
    a = ap.parse_args()

    try:
        if a.id:
            row = find_row(a.id)
        else:
            text = a.statement
            speaker, party = a.speaker, a.party
            if not text:
                text = input("Enter a statement: ").strip()
                if not text:
                    console.print("No statement given.")
                    return 1
                if speaker is None:
                    speaker = input("Speaker (press Enter to skip): ").strip() or None
                if party is None:
                    party = input("Party (press Enter to skip): ").strip() or None
            row, _ = custom_row(SimpleNamespace(text=text, speaker=speaker, party=party, job=None, state=None,
                                                subject=None, venue=None))
            row["label"] = ""  # not from LIAR: no gold label

        # few retries so a dead network fails fast with one friendly line
        client = LLMClient(max_usd=1.0, max_retries=2)
        if sys.platform == "win32":
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        console.print("[dim]Running the courtroom...[/]")
        rec = asyncio.run(run_full(client, row, True))
    except KeyboardInterrupt:
        console.print("Cancelled.")
        return 1
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        console.print(f"[red]{friendly_error(e)}[/]")
        return 2
    show(row, rec, client)
    return 0


if __name__ == "__main__":
    sys.exit(main())
