"""
The pptagent command.

  uv run pptagent make "topic" [--audience ...] [--slides N] [--style IEEE|APA|Harvard]
                                         # research + write + build -> deck.pptx in output/
  uv run pptagent research "topic" [same options]   # research only -> a cited fact sheet
  uv run pptagent build <run folder> [--rewrite]    # deck.pptx from earlier research
  uv run pptagent evaluate               # the test set: make and score decks for eval/topics.toml
  uv run pptagent serve                  # local deck service for Open WebUI (127.0.0.1:8765)
  uv run pptagent check                  # is everything ready? (models, privacy filter, network)
  uv run pptagent privacy "some text"    # what the privacy filter finds and how it would send it
  uv run pptagent audit [-n 20]          # the last requests that left this Mac
  uv run pptagent purge [--logs]         # delete downloaded pages (and the audit log)
"""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from . import config
from .egress import Egress, EgressBlocked
from .llm import LLM, LLMError
from .plan import STYLES, make_plan
from .privacy import PrivacyGuard
from .report import save_run
from .draft import load_draft, save_draft, write_draft
from .paper_check import check_against_papers
from .research import SearchUnavailable, coverage_summary, run_research
from .builder import build_deck
from .slides import check_citations
from .factcheck import fact_check
from .images import find_images
from .review import visual_review, write_report
from .writer import (load_deck, load_research, refresh_agenda, rewrite_slide, save_deck, without_repeats_on_slides,
                     write_deck)

# What each role needs its model to support
REQUIRED = {
    "clerk": ["completion"],
    "reader": ["completion"],
    "lead": ["completion", "tools"],
    "eyes": ["completion", "vision"],
    "checker": ["completion"],
    "expert": ["completion"],
}


def passed(message: str) -> None:
    print(f"  ok    {message}")


def failed(message: str) -> None:
    print(f"  FAIL  {message}")


# ---------------------------------------------------------------- pptagent check

def cmd_check(cfg, args) -> int:
    llm = LLM(cfg)
    problems = check_models(cfg, llm)
    problems += check_privacy(cfg, llm, use_model=not args.no_llm)
    problems += check_network(cfg, live=not args.offline)
    llm.close()
    print(f"\nAudit log: {cfg.paths.logs / 'egress.jsonl'}")
    print("All good." if problems == 0 else f"{problems} problem(s).")
    return 0 if problems == 0 else 1


def check_models(cfg, llm) -> int:
    print("Models (Ollama)")
    try:
        installed = llm.installed()
    except (httpx.HTTPError, KeyError) as e:
        failed(f"Ollama not reachable at {cfg.ollama.url}: {e}")
        return 1

    problems = 0
    for role, model in cfg.models.items():
        if model not in installed:
            failed(f"{role:<8} {model}: not installed (ollama pull {model})")
            problems += 1
            continue
        missing = [need for need in REQUIRED[role] if need not in installed[model]]
        if missing:
            failed(f"{role:<8} {model}: cannot do {', '.join(missing)}")
            problems += 1
        else:
            note = "  (stays loaded)" if role in cfg.resident else ""
            passed(f"{role:<8} {model}{note}")
    return problems


def check_privacy(cfg, llm, use_model: bool) -> int:
    print("Privacy filter")
    guard = PrivacyGuard(cfg, llm)
    problems = 0

    report = guard.check("Email jane.doe@example.com or call +1 415 555 0134 about the 2020-2024 data.", use_llm=False)
    kinds = {f.kind for f in report.findings}
    if kinds == {"email", "phone"}:
        passed("patterns find the email and phone, and leave the years alone")
    else:
        failed(f"unexpected pattern findings: {report.findings}")
        problems += 1

    if not (use_model and cfg.privacy.llm_check):
        return problems
    try:
        # no "my patient ..." wording, so only the model (not a pattern) can catch this name
        report = guard.check("A talk on burnout using notes from Hamza, who sits next to me at work.")
    except LLMError as e:
        failed(f"model check failed: {e}")
        return problems + 1
    if any("Hamza" in f.text for f in report.findings):
        passed(f"model spots a private person's name ({cfg.models[cfg.privacy.model_role]})")
    else:
        failed(f"model missed a private person's name: {report.findings}")
        problems += 1
    return problems


def check_network(cfg, live: bool) -> int:
    print("Network (egress)")
    egress = Egress(cfg)
    problems = 0

    must_refuse = [
        ("https://www.reddit.com/r/science", "blocked host"),
        ("https://example.org/made-up-by-a-model", "not from a search"),
        ("http://api.openalex.org/works", "only https"),
    ]
    for url, expected_reason in must_refuse:
        try:
            egress.check(url)
            failed(f"{url} was allowed")
            problems += 1
        except EgressBlocked as e:
            if expected_reason in str(e):
                passed(f"refuses {url}  ({e})")
            else:
                failed(f"refuses {url}, but for the wrong reason: {e}")
                problems += 1

    if not live:
        print("  skip  live requests (--offline)")
        egress.close()
        return problems

    try:
        response = egress.get("https://api.openalex.org/works", params={"search": "photosynthesis", "per-page": 1},
                              purpose="check", api=True)
        count = response.json()["meta"]["count"]
        passed(f"OpenAlex reachable through the egress gate ({count:,} works match a test query)")
    except (httpx.HTTPError, EgressBlocked, ValueError, KeyError) as e:
        failed(f"OpenAlex request failed: {e}")
        problems += 1

    try:
        egress.search("test", time_range="year")
        passed(f"SearXNG answers at {cfg.search.searxng}")
    except (httpx.HTTPError, EgressBlocked, ValueError) as e:
        failed(f"SearXNG not answering at {cfg.search.searxng} (run ./searxng.sh start): {type(e).__name__}")
        problems += 1

    egress.close()
    return problems


# ---------------------------------------------------------------- pptagent research

def cmd_research(cfg, args) -> int:
    started = time.time()
    llm = LLM(cfg)
    folder = research_topic(cfg, llm, args)
    if folder is None:
        return 1
    print_time_spent(llm, started)
    print(f"\nFact sheet: {folder / 'factsheet.md'}")
    llm.close()
    return 0


def research_topic(cfg, llm, args) -> Path | None:
    """Privacy check, plan and research for args.topic. Returns the run folder with plan.json,
    sources.json, evidence.json and factsheet.md, or None if the privacy step stopped it."""
    topic = privacy_step(cfg, llm, args.topic)
    if topic is None:
        return None
    audience = None
    if args.audience:
        audience = privacy_step(cfg, llm, args.audience)
        if audience is None:
            return None

    print("\nPlanning ...")
    plan = make_plan(llm, topic, audience=audience, slides=args.slides, style=args.style,
                     depth=getattr(args, "depth", None))
    print(f"  {plan.title}")
    print(f"  audience: {plan.audience} | {plan.slide_count} slides | {plan.citation_style} citations "
          f"({plan.domain}) | {plan.depth} depth")
    for q in plan.questions:
        print(f"  {q.id}: {q.question}")

    print("\nDrafting from the model's knowledge ...")
    draft = write_draft(llm, plan)
    llm.unload_big()   # research only needs the small reader and clerk: give them the memory back

    egress = Egress(cfg)
    try:
        library = run_research(llm, egress, plan, cfg.paths.cache, named_papers=draft.papers)
    except SearchUnavailable as e:
        print(f"\nStopped: the search services are refusing requests right now. {e}")
        print("Search limit reached: please try again later.")
        return None
    finally:
        egress.close()

    print("\nChecking the knowledge draft against the sources ...")
    checked = check_against_papers(llm, plan, draft, library)
    print(f"  {checked.supported} confirmed by a source, {checked.corrected} corrected from a source, "
          f"{checked.dropped} dropped, {checked.not_found} not covered (kept as background)")

    folder = cfg.paths.output / f"{slug(plan.title)}-{time.strftime('%Y%m%d-%H%M')}"
    save_run(folder, plan, library)
    save_draft(folder, draft)   # gives the unconfirmed points their B ids
    network = egress.totals
    print(f"\nResearch: {len(library.facts)} facts from {len(library.sources)} sources, "
          f"{sum(1 for points in draft.points for p in points if p.fact_id.startswith('B'))} background points")
    for line in coverage_summary(plan, library):
        print(f"  {line}")
    print(f"  network: {network['requests']} requests, {network['seconds'] / 60:.1f} min (several run at once), "
          f"{network['bytes'] / 1e6:.0f} MB")
    return folder


def print_time_spent(llm, started: float) -> None:
    """Total time, then each model's share (from llm.usage_lines)."""
    print(f"\nDone in {(time.time() - started) / 60:.1f} min")
    for line in llm.usage_lines():
        print(f"  {line}")


def cmd_evaluate(cfg, args) -> int:
    from .evaluate import evaluate, load_topics, score, summary_line
    if args.score:
        result = {"minutes": "?"} | score(args.score)
        print(json.dumps(result, indent=2))
        return 0
    topics = load_topics()
    if args.only:
        topics = topics[args.only - 1:args.only]
    print(f"Evaluation: {len(topics)} topic(s)")
    report = evaluate(topics)
    print(f"\nResults: {report}")
    return 0


def cmd_serve(cfg, args) -> int:
    from .server import serve
    serve(args.port)
    return 0


def cmd_build(cfg, args) -> int:
    folder = Path(args.folder).expanduser().resolve()
    if not (folder / "plan.json").exists():
        sys.exit(f"{folder} is not a research run (no plan.json); run `pptagent research` first")
    started = time.time()
    llm = LLM(cfg)
    deck = write_and_build(cfg, llm, folder, rewrite=args.rewrite, review=not args.no_review)
    print_time_spent(llm, started)
    llm.close()
    if deck is None:
        return 1
    print(f"\nDeck: {deck}")
    return 0


@contextmanager
def one_deck_at_a_time(cfg):
    """Only one deck is made at a time on this Mac, whether it was asked for in the terminal or
    from the chat: two at once fight over the GPU's memory and both slow to a crawl. The lock is
    a file in the output folder; the system frees it when the process ends, even after a crash."""
    cfg.paths.output.mkdir(parents=True, exist_ok=True)
    with open(cfg.paths.output / ".deck.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Waiting for another deck to finish ...", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)   # waits here until the other deck is done
        yield


def cmd_make(cfg, args) -> int:
    with one_deck_at_a_time(cfg):
        return make_one_deck(cfg, args)


def make_one_deck(cfg, args) -> int:
    started = time.time()
    llm = LLM(cfg)
    folder = research_topic(cfg, llm, args)
    deck = write_and_build(cfg, llm, folder, review=not args.no_review) if folder else None
    print_time_spent(llm, started)
    llm.close()
    if deck is None:
        return 1
    print(f"\nDeck: {deck}")
    print(f"Fact sheet: {folder / 'factsheet.md'}")
    return 0


def write_and_build(cfg, llm, folder: Path, rewrite: bool = False, review: bool = True) -> Path | None:
    """deck.pptx for a research run. Reuses deck.json if it exists (unless rewrite), else writes it.
    With review: fact-check before building, look at the built slides after, write review.md."""
    plan, facts, sources = load_research(folder)
    deck = None if rewrite else load_deck(folder)
    if deck is None:
        print("\nWriting slides ...")
        llm.unload_resident()   # writing only needs the lead model; give it all the memory
        deck = write_deck(llm, plan, facts, sources, draft=load_draft(folder))
        save_deck(deck, folder)
    else:
        print("\nUsing the existing deck.json (add --rewrite to write the slides again)")

    if any(slide.kind == "image" and slide.picture is None for slide in deck.slides):
        print("\nFinding photos ...")
        egress = Egress(cfg)
        deck = find_images(llm, egress, deck, folder)
        egress.close()
        save_deck(deck, folder)

    fact_findings, claims_checked = [], 0
    if review:
        print("\nFact-checking ...")
        checked = fact_check(llm, deck, facts,
                             rewrite=lambda slide, reasons: rewrite_slide(llm, deck, slide, reasons, facts))
        deck, fact_findings, claims_checked = checked.deck, checked.findings, checked.claims
        deck = without_repeats_on_slides(deck)   # the check's corrections can make two points say the same
        deck = refresh_agenda(deck)   # a part whose slides were all removed leaves the agenda too
        print(f"  {len(fact_findings)} claim(s) flagged; details in review.md")
        save_deck(deck, folder)

    problems = check_citations(deck, facts)
    if problems:
        print("\nNot built: the citations have problems")
        for problem in problems:
            print(f"  {problem}")
        return None
    path = build_deck(deck, facts, sources, folder / "deck.pptx")

    if review:
        print("\nReviewing the slides ...")
        reviewed, visual, ran = visual_review(llm, deck, path, folder)
        if reviewed != deck:
            deck = reviewed
            save_deck(deck, folder)
            path = build_deck(deck, facts, sources, folder / "deck.pptx")
        report = write_report(folder, deck, fact_findings, visual, ran, cfg.models, claims_checked)
        print(f"  review: {report}")
    return path


def privacy_step(cfg, llm, text: str) -> str | None:
    """The text to work with (personal details removed if needed), or None to stop."""
    report = PrivacyGuard(cfg, llm).check(text)
    if report.clean:
        return text

    print("Personal details found in your request:")
    for finding in report.findings:
        print(f"  {finding.kind:<22} {finding.text}")

    action = cfg.privacy.on_pii
    if action == "stop":
        print("Stopping (privacy.on_pii = \"stop\" in config.toml).")
        return None
    if action == "redact":
        print(f"Continuing without them: {report.redacted}")
        return report.redacted
    if not sys.stdin.isatty():
        print("Cannot ask you here (not an interactive terminal), so stopping.")
        return None
    answer = input("[r] remove them and continue  [k] keep them (e.g. a public figure)  [N] stop: ").strip().lower()
    if answer == "r":
        return report.redacted
    if answer == "k":
        return text
    return None


def slug(text: str) -> str:
    """"Perovskite Solar Cells: 2026 Update" -> "perovskite-solar-cells-2026-update" """
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


# ---------------------------------------------------------------- the other commands

def cmd_privacy(cfg, args) -> int:
    llm = None if args.no_llm else LLM(cfg)
    report = PrivacyGuard(cfg, llm).check(args.text, use_llm=not args.no_llm)
    if report.clean:
        print("No personal details found.")
    for finding in report.findings:
        print(f"  {finding.kind:<22} {finding.text}")
    print(f"\nWould be sent as: {report.redacted}")
    return 0


def cmd_audit(cfg, args) -> int:
    path = cfg.paths.logs / "egress.jsonl"
    if not path.exists():
        print("Nothing has left this Mac yet.")
        return 0
    for line in path.read_text().splitlines()[-args.n:]:
        entry = json.loads(line)
        if "blocked" in entry:
            outcome = f"BLOCKED: {entry['blocked']}"
        elif "error" in entry:
            outcome = entry["error"]
        elif "status" in entry:
            outcome = f"{entry['status']}, {entry['bytes']:,} bytes"
        else:
            outcome = "unfinished (interrupted)"
        took = f" in {entry['seconds']}s" if "seconds" in entry else ""
        params = f" {entry['params']}" if entry.get("params") else ""
        redacted = f"  ({entry['redacted']} personal details removed)" if entry.get("redacted") else ""
        print(f"{entry['time']}  {entry['purpose']:<16} {entry['url']}{params}  -> {outcome}{took}{redacted}")
    return 0


def cmd_purge(cfg, args) -> int:
    folders = [cfg.paths.cache]
    if args.logs:
        folders.append(cfg.paths.logs)
    for folder in folders:
        if folder.exists():
            shutil.rmtree(folder)
            print(f"deleted {folder}")
    return 0


# ---------------------------------------------------------------- entry point

def add_topic_options(parser) -> None:
    """The options `make` and `research` share."""
    parser.add_argument("topic")
    parser.add_argument("--audience", help="who the deck is for (default: the model decides)")
    parser.add_argument("--slides", type=int, help="number of slides (default: the model decides, 15-20)")
    parser.add_argument("--style", choices=STYLES, help="citation style (default: chosen from the topic's field)")
    parser.add_argument("--depth", choices=["general", "technical"],
                        help="technical: deep detail for specialists (default: chosen from the audience)")


LONG_COMMANDS = ("make", "research", "build", "evaluate")   # these take many minutes


def stay_awake() -> None:
    """Keep the Mac from going to sleep while this command runs (a deck left running at night
    otherwise pauses until morning). macOS's own `caffeinate` lets go when this process ends;
    the screen may still turn off."""
    if shutil.which("caffeinate"):
        # -i: no idle sleep; -s: no system sleep while on power (a Mac that dozed off once only
        # woke for seconds every 15 minutes, and a 5-minute step took 4 hours)
        subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser(prog="pptagent", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    make = commands.add_parser("make", help="research a topic and build the deck, in one go")
    add_topic_options(make)
    make.add_argument("--no-review", action="store_true", help="skip the fact-check and the visual review")

    research = commands.add_parser("research", help="plan and research a topic into a cited fact sheet")
    add_topic_options(research)

    build = commands.add_parser("build", help="make deck.pptx from a research run folder")
    build.add_argument("folder", help="a folder in output/ made by `research` or `make`")
    build.add_argument("--rewrite", action="store_true", help="write the slides again, even if deck.json exists")
    build.add_argument("--no-review", action="store_true", help="skip the fact-check and the visual review")

    evaluate = commands.add_parser("evaluate", help="make and score the test-set decks")
    evaluate.add_argument("--only", type=int, help="just this topic (1 = the first)")
    evaluate.add_argument("--score", type=Path, metavar="FOLDER", help="score a finished run instead")

    serve = commands.add_parser("serve", help="local deck service for Open WebUI")
    serve.add_argument("--port", type=int, default=8765)

    check = commands.add_parser("check", help="check models, privacy filter and network rules")
    check.add_argument("--offline", action="store_true", help="skip the live internet requests")
    check.add_argument("--no-llm", action="store_true", help="skip the model privacy test")

    priv = commands.add_parser("privacy", help="show what the privacy filter finds in a text")
    priv.add_argument("text")
    priv.add_argument("--no-llm", action="store_true", help="patterns only")

    audit = commands.add_parser("audit", help="show the last requests that left this Mac")
    audit.add_argument("-n", type=int, default=20, help="how many (default 20)")

    purge = commands.add_parser("purge", help="delete cached downloads")
    purge.add_argument("--logs", action="store_true", help="also delete the audit log")

    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # show progress line by line, even in a log file
    try:
        cfg = config.load()
    except config.ConfigError as e:
        sys.exit(f"config error: {e}")

    if args.command in LONG_COMMANDS:
        stay_awake()
    handlers = {"evaluate": cmd_evaluate, "serve": cmd_serve, "make": cmd_make, "research": cmd_research, "build": cmd_build, "check": cmd_check, "privacy": cmd_privacy,
                "audit": cmd_audit, "purge": cmd_purge}
    sys.exit(handlers[args.command](cfg, args))
