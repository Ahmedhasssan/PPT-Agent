"""
AI illustrations, made on this Mac when no suitable real photo exists for an image slide.

The image model is Z-Image-Turbo (Apache-2.0), run with mflux from tools/mflux (installed by
./install-tools.sh). Nothing leaves the Mac: the prompt and the picture stay local.

Research slides must not show invented facts, so every illustration:
  - avoids anything that carries writing (a negative prompt: no text, numbers, charts, ...);
  - is checked by the vision model: it must show the subject, contain no text or numbers at
    all, and look professional; otherwise a new one is made with another seed (MAX_TRIES);
  - is labelled "AI-generated illustration" on its slide and on the image-credits slide.
"""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

from .llm import LLMError
from .slides import ImageRequest, Picture

MFLUX = Path(__file__).resolve().parents[2] / "tools" / "mflux" / "bin" / "mflux-generate-z-image-turbo"
IMAGE_MODEL = "mflux-community/z-image-turbo-mflux-q8"
WIDTH, HEIGHT = 1344, 768          # about 16:9, multiples of 16 as the model needs
STEPS = 9
MAX_TRIES = 3
GENERATE_SECONDS = 300

STYLE = ("Clean editorial illustration for a research presentation. Flat vector style, simple shapes, "
         "muted blue and grey palette, plain white background, calm and professional.")
NEGATIVE = ("text, letters, numbers, digits, words, writing, labels, captions, signs, logos, watermark, "
            "calendar, chart, graph, screen with text, document with text, cluttered, photorealistic")


class IllustrationError(Exception):
    pass


def available() -> bool:
    return MFLUX.exists()


def illustration_prompt(request: ImageRequest) -> str:
    return f"{request.caption} Showing: {request.query}. {STYLE} No text, letters or numbers anywhere."


def generate(prompt: str, path: Path, seed: int) -> Path:
    """Draw one illustration with Z-Image-Turbo (about 20 s, 7.5 GB of memory)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [str(MFLUX), "--model", IMAGE_MODEL, "--base-model", "z-image-turbo",
               "--prompt", prompt, "--negative-prompt", NEGATIVE,
               "--width", str(WIDTH), "--height", str(HEIGHT), "--steps", str(STEPS),
               "--seed", str(seed), "--output", str(path)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=GENERATE_SECONDS)
    except subprocess.TimeoutExpired:
        raise IllustrationError(f"no illustration within {GENERATE_SECONDS} s") from None
    if result.returncode != 0 or not path.exists():
        raise IllustrationError(f"mflux failed: {result.stderr.strip()[-300:]}")
    return path


class Review(BaseModel):
    shows_subject: bool = Field(description="true if the picture clearly shows the requested subject")
    has_text: bool = Field(description="true if ANY letters, words, numbers or digits are visible, even small or garbled")
    professional: bool = Field(description="true if it is clean and suitable for a research presentation")
    reason: str = Field(description="one short sentence")


REVIEW_PROMPT = """This is an illustration for a slide in a research presentation.
It should show: {query}
Caption under it: "{caption}"
Look carefully. Answer: does it clearly show the subject? Is there ANY text, letter, word,
number or digit in it, even small, blurred or nonsense? Is it clean and professional?"""


def review(llm, request: ImageRequest, path: Path) -> Review | None:
    """The vision model's verdict on one illustration, or None if it gave no usable answer."""
    picture = base64.b64encode(path.read_bytes()).decode()
    prompt = REVIEW_PROMPT.format(query=request.query, caption=request.caption)
    try:
        reply = llm.chat("eyes", [{"role": "user", "content": prompt, "images": [picture]}],
                         schema=Review.model_json_schema(), think=False, max_tokens=1000)
        return Review.model_validate_json(reply.text)
    except (LLMError, ValueError):
        return None


def make_illustration(llm, request: ImageRequest, folder: Path, name: str, log=print) -> Picture | None:
    """An approved AI illustration for one image request, saved as images/<name>.png, or None."""
    if not available():
        log("      AI illustrations are not installed (run ./install-tools.sh)")
        return None
    path = folder / "images" / f"{name}.png"
    prompt = illustration_prompt(request)
    for attempt in range(1, MAX_TRIES + 1):
        llm.unload_all()                       # the image model needs the memory the language models hold
        try:
            generate(prompt, path, seed=attempt * 101)
        except IllustrationError as e:
            log(f"      illustration attempt {attempt}: {e}")
            continue
        verdict = review(llm, request, path)
        if verdict and verdict.shows_subject and not verdict.has_text and verdict.professional:
            log(f"      AI illustration accepted (attempt {attempt}): {verdict.reason[:120]}")
            return Picture(file=path.name, title=request.query, creator="", licence="AI-generated illustration",
                           licence_url="", page_url="", library="Z-Image-Turbo, generated locally",
                           ai_generated=True)
        log(f"      illustration attempt {attempt} rejected ({failed_checks(verdict)}): "
            f"{verdict.reason[:120] if verdict else ''}")
    path.unlink(missing_ok=True)
    return None


def failed_checks(verdict: Review | None) -> str:
    """Which checks failed, in words: "has text, not professional" """
    if verdict is None:
        return "no usable review"
    failed = []
    if not verdict.shows_subject:
        failed.append("does not show the subject")
    if verdict.has_text:
        failed.append("has text")
    if not verdict.professional:
        failed.append("not professional")
    return ", ".join(failed)
