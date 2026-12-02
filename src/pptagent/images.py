"""
Find a real, freely licensed photo for each image slide.

For every image slide the writer only says what to look for ("insulin pen injection") and a
caption. This file:
  1. searches Wikimedia Commons and Openverse (Openverse is skipped if it is not answering);
  2. keeps only free licences: public domain, CC0, CC BY and CC BY-SA
     (no "non-commercial" or "no-derivatives" licences);
  3. keeps only photos at least MIN_WIDTH pixels wide;
  4. downloads the best few through the network gate;
  5. lets the vision model ("eyes") pick the most relevant, professional one, or none;
  6. removes hidden photo data (camera, GPS location) and resizes it.

The photo's title, author, licence and page are recorded so the slide and the image-credits
slide can credit it properly. With no suitable photo, an AI illustration is made instead
(see illustrations.py); if that fails too, the slide becomes a bullets slide (if it has
points) or is left out.
"""
from __future__ import annotations

import base64
import html
import io
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from PIL import Image
from pydantic import BaseModel, Field

from .egress import Egress, EgressBlocked
from .illustrations import make_illustration
from .llm import LLMError
from .slides import Deck, ImageRequest, Picture, Slide

MIN_WIDTH = 1200        # pixels; smaller photos look soft on a projector
MAX_SIDE = 2000         # pixels; larger adds file size without visible gain
CANDIDATES = 4          # photos shown to the vision model
FREE_LICENCES = re.compile(r"^(public domain|pdm|cc0|cc by( \d(\.\d)?)?|cc by-sa( \d(\.\d)?)?)$", re.I)


@dataclass
class Candidate:
    image_url: str
    page_url: str
    title: str
    creator: str
    licence: str
    licence_url: str
    width: int
    library: str

WIKIMEDIA_WAIT = 5   # seconds to wait before asking Wikimedia again after "too many requests"

def is_free(licence: str) -> bool:
    """Public domain, CC0, CC BY or CC BY-SA (any version); nothing non-commercial or no-derivatives."""
    return bool(FREE_LICENCES.match(licence.strip()))


def plain_text(markup: str) -> str:
    """Wikimedia gives author names as HTML; keep only the text."""
    return html.unescape(re.sub(r"<[^>]+>", "", markup or "")).strip()


# ---------------------------------------------------------------- searching


def search_wikimedia(egress: Egress, query: str) -> list[Candidate]:
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": 6, "gsrlimit": 12,
        "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1600,
    }
    response = egress.get("https://commons.wikimedia.org/w/api.php", purpose="search images", api=True, params=params)
    if response.status_code == 429:   # too many requests: wait as asked (briefly) and try once more
        wait = response.headers.get("retry-after", "")
        time.sleep(min(int(wait), WIKIMEDIA_WAIT) if wait.isdigit() else WIKIMEDIA_WAIT)
        response = egress.get("https://commons.wikimedia.org/w/api.php", purpose="search images", api=True,
                              params=params)
    response.raise_for_status()
    found = []
    for page in (response.json().get("query") or {}).get("pages", {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {})
        value = lambda key: (meta.get(key) or {}).get("value", "")
        if info.get("mime") not in ("image/jpeg", "image/png"):
            continue
        found.append(Candidate(
            image_url=info.get("thumburl") or info.get("url", ""),
            page_url=info.get("descriptionurl", ""),
            title=page.get("title", "").removeprefix("File:").rsplit(".", 1)[0],
            creator=plain_text(value("Artist")),
            licence=plain_text(value("LicenseShortName")),
            licence_url=value("LicenseUrl"),
            width=int(info.get("width") or 0),
            library="Wikimedia Commons",
        ))
    egress.register(c.image_url for c in found)   # the photos themselves may now be downloaded
    return found


def search_openverse(egress: Egress, query: str) -> list[Candidate]:
    response = egress.get("https://api.openverse.org/v1/images/", purpose="search images", api=True,
                          params={"q": query, "license": "by,by-sa,cc0,pdm", "page_size": 12})
    response.raise_for_status()
    found = []
    for item in response.json().get("results", []):
        code = (item.get("license") or "").lower()
        name = {"cc0": "CC0", "pdm": "Public domain"}.get(code, f"CC {code.upper()} {item.get('license_version') or ''}")
        found.append(Candidate(
            image_url=item.get("url", ""),
            page_url=item.get("foreign_landing_url", ""),
            title=item.get("title") or "",
            creator=item.get("creator") or "",
            licence=name.strip(),
            licence_url=item.get("license_url") or "",
            width=int(item.get("width") or 0),
            library="Openverse",
        ))
    egress.register(c.image_url for c in found)
    return found


def find_candidates(egress: Egress, query: str, log=print) -> list[Candidate]:
    """Free-licence, large-enough photos from both libraries, Wikimedia first."""
    found = []
    for search in (search_wikimedia, search_openverse):
        try:
            found += search(egress, query)
        except (httpx.HTTPError, EgressBlocked, ValueError) as e:
            log(f"    {search.__name__.removeprefix('search_')} not available: {type(e).__name__}")
    return [c for c in found if is_free(c.licence) and c.width >= MIN_WIDTH and c.image_url]


# ---------------------------------------------------------------- downloading


def download(egress: Egress, candidate: Candidate, path: Path) -> Path | None:
    """Save the photo as a clean JPEG: no hidden data (camera, GPS), at most MAX_SIDE pixels."""
    try:
        response = egress.get(candidate.image_url, purpose="download image")
        response.raise_for_status()
        photo = Image.open(io.BytesIO(response.content))
        photo.load()
    except (httpx.HTTPError, EgressBlocked, OSError):
        return None
    photo = photo.convert("RGB")               # also drops transparency and colour-profile quirks
    photo.thumbnail((MAX_SIDE, MAX_SIDE))      # shrinks only if larger, keeps proportions
    clean = Image.new("RGB", photo.size)       # a fresh image carries no metadata at all
    clean.paste(photo)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean.save(path, "JPEG", quality=88)
    return path


# ---------------------------------------------------------------- choosing


class Choice(BaseModel):
    number: int = Field(description="the number of the best photo, or 0 if none is suitable")
    reason: str = Field(description="one short sentence")


EYES_PROMPT = """These {count} photos are candidates for a slide in a research presentation.
The slide needs: {query}
Caption under the photo: "{caption}"

Pick the photo that best shows this, and looks professional: clear, well lit, not cluttered,
no watermark, no large text. Answer 0 if none of them really fits. Photos are numbered 1 to {count}
in the order given."""


def choose(llm, request: ImageRequest, photos: list[Path], log=print) -> int:
    """The vision model's pick: an index into photos, or -1 for none."""
    pictures = [base64.b64encode(path.read_bytes()).decode() for path in photos]
    prompt = EYES_PROMPT.format(count=len(photos), query=request.query, caption=request.caption)
    try:
        reply = llm.chat("eyes", [{"role": "user", "content": prompt, "images": pictures}],
                         schema=Choice.model_json_schema(), think=False, max_tokens=1000)
        choice = Choice.model_validate_json(reply.text)
    except (LLMError, ValueError) as e:
        log(f"      the vision model gave no usable answer: {type(e).__name__}")
        return -1
    log(f"      vision model: {choice.reason[:160]}")
    return choice.number - 1 if 1 <= choice.number <= len(photos) else -1


def find_picture(llm, egress: Egress, request: ImageRequest, folder: Path, name: str, log=print) -> Picture | None:
    """A free, relevant, clean photo for one image request, saved as images/<name>.jpg."""
    candidates = find_candidates(egress, request.query, log)[:CANDIDATES]
    downloaded = []
    for number, candidate in enumerate(candidates):
        path = download(egress, candidate, folder / "images" / f"{name}-option{number}.jpg")
        if path:
            downloaded.append((candidate, path))
    if not downloaded:
        return None
    pick = choose(llm, request, [path for _, path in downloaded], log)
    for index, (_, path) in enumerate(downloaded):
        if index != pick:
            path.unlink()                         # keep only the chosen photo
    if pick < 0:
        return None
    candidate, path = downloaded[pick]
    final = path.rename(folder / "images" / f"{name}.jpg")
    return Picture(file=final.name, title=candidate.title, creator=candidate.creator, licence=candidate.licence,
                   licence_url=candidate.licence_url, page_url=candidate.page_url, library=candidate.library)


def find_images(llm, egress: Egress, deck: Deck, folder: Path, log=print) -> Deck:
    """Fill in a photo for every image slide; slides without a suitable photo are changed or left out."""
    slides = []
    for number, slide in enumerate(deck.slides, start=1):
        if slide.kind != "image" or slide.picture:
            slides.append(slide)
            continue
        log(f"    slide {number}: looking for a photo of {slide.image.query!r}")
        picture = find_picture(llm, egress, slide.image, folder, f"slide{number:02d}", log)
        if not picture:
            log("      no suitable photo; trying an AI illustration")
            picture = make_illustration(llm, slide.image, folder, f"slide{number:02d}", log)
        if picture:
            log(f"      using: {picture.title[:60]} ({picture.licence}, {picture.library})")
            slides.append(slide.model_copy(update={"picture": picture}))
        elif len(slide.bullets) >= 2:
            log("      no suitable photo; the slide keeps its points without one")
            slides.append(Slide(kind="bullets", title=slide.title, bullets=slide.bullets, notes=slide.notes))
        else:
            log("      no suitable photo; slide left out")
    return deck.model_copy(update={"slides": slides})
