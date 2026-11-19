"""
Visual review: look at every finished slide the way a person would.

The .pptx is turned into one picture per slide by Microsoft PowerPoint (or Keynote if PowerPoint
is not installed), scripted in the background, and
the vision model ("eyes") looks at each picture for text that overflows or is cut off, things
that overlap, anything hard to read, and photos that do not fit the slide.

A photo that does not fit is removed (the slide keeps its points, or is left out if it had
none) and the deck is built again. Everything else is listed in the report for a human, since
layout problems need judgement to fix.

If neither app can render the slides, the review is skipped and the report says so.
"""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel, Field

from .llm import LLMError
from .slides import Deck, Slide

RENDER_SECONDS = 180
POWERPOINT = Path("/Applications/Microsoft PowerPoint.app")
# PowerPoint is sandboxed: it may only write inside its own container folder
POWERPOINT_FOLDER = Path.home() / "Library/Containers/com.microsoft.Powerpoint/Data/Documents/pptagent-render"


@dataclass
class VisualFinding:
    slide: int
    kind: str
    detail: str
    action: str = "reported"


def render(pptx: Path, folder: Path) -> list[Path]:
    """One PNG per slide: through PowerPoint if it is installed, else Keynote; [] if neither works."""
    if POWERPOINT.exists():
        pictures = render_with_powerpoint(pptx, folder)
        if pictures:
            return pictures
    return render_with_keynote(pptx, folder)


def render_with_powerpoint(pptx: Path, folder: Path) -> list[Path]:
    """PowerPoint saves a uniquely named copy as PDF (in its own folder), and each PDF page
    becomes a PNG. Only that copy is opened and closed, never the user's own presentations."""
    POWERPOINT_FOLDER.mkdir(parents=True, exist_ok=True)
    name = f"pptagent-review-{int(time.time())}"
    copy, pdf = POWERPOINT_FOLDER / f"{name}.pptx", POWERPOINT_FOLDER / f"{name}.pdf"
    shutil.copy(pptx, copy)
    script = f'''
        with timeout of {RENDER_SECONDS} seconds
            tell application "Microsoft PowerPoint"
                open POSIX file "{copy}"
                delay 2
                set theDeck to presentation "{copy.name}"
                save theDeck in ((POSIX file "{pdf}") as string) as save as PDF
                close theDeck saving no
            end tell
        end timeout'''
    try:
        subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=RENDER_SECONDS + 30)
        return pdf_to_pictures(pdf, folder) if pdf.exists() else []
    except subprocess.TimeoutExpired:
        return []
    finally:
        copy.unlink(missing_ok=True)
        pdf.unlink(missing_ok=True)


def pdf_to_pictures(pdf: Path, folder: Path, dpi: int = 110) -> list[Path]:
    """One PNG per PDF page (110 dpi is plenty for the vision model to read a slide)."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    pictures = []
    with pymupdf.open(pdf) as document:
        for number, page in enumerate(document, start=1):
            path = folder / f"slide-{number:03d}.png"
            page.get_pixmap(dpi=dpi).save(path)
            pictures.append(path)
    return pictures


def render_with_keynote(pptx: Path, folder: Path) -> list[Path]:
    """One PNG per slide, made by Keynote; an empty list if Keynote cannot do it.

    Keynote opens a fresh copy with a unique name (opening a file it already has open gives
    nothing back), we wait until that document appears (Keynote names it without ".pptx"),
    export it, and close only that copy, never any of the user's own Keynote documents."""
    if shutil.which("osascript") is None:
        return []
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    copy = folder / f"review-{int(time.time())}.pptx"
    shutil.copy(pptx, copy)
    images = folder / "slides"
    script = f'''
        with timeout of {RENDER_SECONDS} seconds
            tell application "Keynote"
                open POSIX file "{copy}"
                set theDeck to missing value
                repeat 60 times
                    if exists document "{copy.stem}" then
                        set theDeck to document "{copy.stem}"
                        exit repeat
                    end if
                    delay 0.5
                end repeat
                if theDeck is missing value then error "Keynote did not open the deck"
                export theDeck to POSIX file "{images}" as slide images with properties {{image format:PNG}}
                close theDeck saving no
            end tell
        end timeout'''
    try:
        subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=RENDER_SECONDS + 30)
    except subprocess.TimeoutExpired:
        return []
    finally:
        copy.unlink(missing_ok=True)
    return sorted(images.glob("*.png")) if images.exists() else []


class Problem(BaseModel):
    kind: Literal["text_overflow", "overlap", "hard_to_read", "image_does_not_fit", "other"]
    detail: str = Field(description="one short sentence: what and where")


class Look(BaseModel):
    problems: list[Problem] = Field(description="empty if the slide looks right")


LOOK_PROMPT = """This is one slide of a finished research presentation. Its title is "{title}".
Look at it as a careful reviewer. List only real problems:
- text_overflow: text running outside its box or off the slide, or cut off;
- overlap: text, chart, picture or lines covering each other;
- hard_to_read: text too small, too faint, or crowded;
- image_does_not_fit: a photo or illustration that does not match the slide's title and caption;
- other: anything else that looks clearly wrong.
Return {{"problems": []}} if the slide looks right."""


def look_at(llm, picture: Path, title: str) -> list[Problem] | None:
    """The vision model's problems with one slide picture, or None if it gave no usable answer."""
    image = base64.b64encode(picture.read_bytes()).decode()
    try:
        reply = llm.chat("eyes", [{"role": "user", "content": LOOK_PROMPT.format(title=title), "images": [image]}],
                         schema=Look.model_json_schema(), think=False, max_tokens=1500, timeout=180)
        return Look.model_validate_json(reply.text).problems
    except (LLMError, ValueError):
        return None


def visual_review(llm, deck: Deck, pptx: Path, folder: Path, log=print) -> tuple[Deck, list[VisualFinding], bool]:
    """(the deck with poorly fitting photos removed, what was found, whether the review could run)."""
    pictures = render(pptx, folder / "review")
    if not pictures:
        log("    visual review skipped: neither PowerPoint nor Keynote could render the slides")
        return deck, [], False
    findings, slides = [], []
    for number, slide in enumerate(deck.slides, start=1):
        problems = look_at(llm, pictures[number - 1], slide.title) if number <= len(pictures) else None
        if problems is None:
            slides.append(slide)
            continue
        replacement = slide
        for problem in problems:
            finding = VisualFinding(number, problem.kind, problem.detail)
            if problem.kind == "image_does_not_fit" and slide.picture is not None:
                replacement = without_picture(slide)
                finding.action = "picture removed" if replacement else "picture and slide removed"
            findings.append(finding)
            log(f"    slide {number}: {problem.kind}: {problem.detail[:100]} ({finding.action})")
        if replacement is not None:
            slides.append(replacement)
    return deck.model_copy(update={"slides": slides}), findings, True


def without_picture(slide: Slide) -> Slide | None:
    """An image slide whose picture is unsuitable: its points as a bullets slide, or None."""
    if len(slide.bullets) >= 2:
        return Slide(kind="bullets", title=slide.title, bullets=slide.bullets, notes=slide.notes)
    return None


# ---------------------------------------------------------------- the report


def write_report(folder: Path, deck: Deck, fact_findings: list, visual: list[VisualFinding], visual_ran: bool,
                 models: dict[str, str], claims_checked: int = 0) -> Path:
    """review.md: everything the fact-check and the visual review found, and what was done.
    review.json: the same as totals, for scoring runs (pptagent evaluate)."""
    write_totals(folder, fact_findings, visual, visual_ran, claims_checked)
    lines = [f"# Review: {deck.title}", "",
             f"Fact-checked by {models['checker']}; slides reviewed by {models['eyes']}.", ""]
    actions = [f.action for f in fact_findings]
    lines += ["## Fact-check", "",
              f"{len(fact_findings)} claim(s) flagged: "
              f"{sum(a.startswith('removed') for a in actions)} removed, "
              f"{sum(a.startswith('corrected') for a in actions)} corrected, "
              f"{sum(a.startswith('title rewritten') for a in actions)} title(s) rewritten, "
              f"{sum(a.startswith('kept') for a in actions)} kept for a human look.", ""]
    if fact_findings:
        lines += ["| Slide | Verdict | Claim | Why | Done |", "|---|---|---|---|---|"]
        lines += [f"| {f.slide} | {f.verdict} | {cell(f.claim.text)} | {cell(f.reason)} | {cell(f.action)} |"
                  for f in fact_findings]
    lines += ["", "## Visual review", ""]
    if not visual_ran:
        lines.append("Skipped: neither PowerPoint nor Keynote could render the slides.")
    elif not visual:
        lines.append("No problems seen.")
    else:
        lines += ["| Slide | Problem | Detail | Done |", "|---|---|---|---|"]
        lines += [f"| {v.slide} | {v.kind} | {cell(v.detail)} | {v.action} |" for v in visual]
    pictures = [(number, slide.picture) for number, slide in enumerate(deck.slides, start=1) if slide.picture]
    lines += ["", "## Pictures", ""]
    lines += [f"- Slide {number}: {'AI-generated illustration' if p.ai_generated else p.title} "
              f"({p.licence}, {p.library}) {p.page_url}".rstrip() for number, p in pictures] or ["None."]
    path = folder / "review.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def write_totals(folder: Path, fact_findings: list, visual: list[VisualFinding], visual_ran: bool,
                 claims_checked: int) -> None:
    def count(prefix):
        return sum(f.action.startswith(prefix) for f in fact_findings)
    totals = {"claims_checked": claims_checked,
              "partly": sum(f.verdict == "partly" for f in fact_findings),
              "unsupported": sum(f.verdict == "unsupported" for f in fact_findings),
              "removed": count("removed"), "corrected": count("corrected"),
              "titles_rewritten": count("title rewritten"),
              "visual_review_ran": visual_ran,
              "layout_problems": sum(v.kind != "image_does_not_fit" for v in visual),
              "pictures_removed": sum(v.kind == "image_does_not_fit" for v in visual)}
    (folder / "review.json").write_text(json.dumps(totals, indent=2))


def cell(text: str) -> str:
    """Text that is safe inside a markdown table cell."""
    return text.replace("|", "/").replace("\n", " ")
