"""
The pptagent command.

  uv run pptagent check                  # is everything ready? (models, privacy filter, network)
  uv run pptagent privacy "some text"    # what the privacy filter finds and how it would send it
  uv run pptagent audit [-n 20]          # the last requests that left this Mac
  uv run pptagent purge [--logs]         # delete downloaded pages (and the audit log)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys

import httpx

from . import config
from .egress import Egress, EgressBlocked
from .llm import LLM, LLMError
from .privacy import PrivacyGuard

# What each role needs its model to support
REQUIRED = {
    "clerk": ["completion"],
    "reader": ["completion"],
    "lead": ["completion", "tools"],
    "eyes": ["completion", "vision"],
    "checker": ["completion"],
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
        report = guard.check("Summarise the treatment history of my patient Sara Malik for a talk on diabetes.")
    except LLMError as e:
        failed(f"clerk model check failed: {e}")
        return problems + 1
    if any("Sara Malik" in f.text for f in report.findings):
        passed(f"clerk model spots a private person's name ({cfg.models['clerk']})")
    else:
        failed(f"clerk model missed a private person's name: {report.findings}")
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

def main() -> None:
    parser = argparse.ArgumentParser(prog="pptagent", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="check models, privacy filter and network rules")
    check.add_argument("--offline", action="store_true", help="skip the live internet requests")
    check.add_argument("--no-llm", action="store_true", help="skip the clerk-model privacy test")

    priv = commands.add_parser("privacy", help="show what the privacy filter finds in a text")
    priv.add_argument("text")
    priv.add_argument("--no-llm", action="store_true", help="patterns only")

    audit = commands.add_parser("audit", help="show the last requests that left this Mac")
    audit.add_argument("-n", type=int, default=20, help="how many (default 20)")

    purge = commands.add_parser("purge", help="delete cached downloads")
    purge.add_argument("--logs", action="store_true", help="also delete the audit log")

    args = parser.parse_args()
    try:
        cfg = config.load()
    except config.ConfigError as e:
        sys.exit(f"config error: {e}")

    handlers = {"check": cmd_check, "privacy": cmd_privacy, "audit": cmd_audit, "purge": cmd_purge}
    sys.exit(handlers[args.command](cfg, args))
