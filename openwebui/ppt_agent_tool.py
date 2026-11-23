"""
title: PPT-Agent
description: Make a researched, cited PowerPoint deck with the local PPT-Agent and attach the .pptx to the chat.
version: 0.3.0
requirements:
"""
# Paste this whole file into Open WebUI: Workspace -> Tools -> + (new tool).
# Then open the tool's settings (the gear) and paste the key from PPT-Agent/serve.key.
# The deck service must be running on the Mac:  cd ~/Documents/PPT-Agent && uv run pptagent serve

import asyncio
import io
import time

import aiohttp
from pydantic import BaseModel, Field

POLL_SECONDS = 5
GIVE_UP_MINUTES = 60
# the deck's log line that starts each stage -> what the chat shows
STAGES = [("Writing slides", "Writing the slides"), ("Finding photos", "Finding pictures"),
          ("Fact-checking", "Fact-checking every claim"), ("Reviewing the slides", "Checking the layout")]


def whole_number(value) -> int:
    """12, "12", "12.0" or " 12 slides" -> 12; anything else -> 0 (the agent decides)."""
    try:
        return int(float(str(value).split()[0]))
    except (ValueError, IndexError):
        return 0


def progress(log: list) -> str:
    """A short, friendly line for where the deck is now, from its log."""
    for marker, stage in reversed(STAGES):
        if any(marker in line for line in log):
            return stage
    facts = sum(int(line.split()[0]) for line in log if line.split()[1:2] == ["facts"] and line.split()[0].isdigit())
    return f"Researching: {facts} facts found so far" if facts else "Researching the topic"


class Tools:
    class Valves(BaseModel):
        service_url: str = Field("http://host.docker.internal:8765", description="where `pptagent serve` listens")
        key: str = Field("", description="the key in PPT-Agent/serve.key")

    def __init__(self):
        self.valves = self.Valves()

    async def make_presentation(
        self,
        topic: str,
        audience: str = "",
        slides: str = "",
        citation_style: str = "",
        depth: str = "",
        __user__: dict = None,
        __request__=None,
        __event_emitter__=None,
    ) -> str:
        """
        Research a topic on the web and make a cited PowerPoint (.pptx) presentation about it.
        Takes several minutes. Use it when the user asks for slides, a deck or a presentation.
        :param topic: what the presentation is about, in the user's words
        :param audience: who it is for, e.g. "first-year medical students" (optional)
        :param slides: how many slides, a whole number from 5 to 30 (optional; leave empty to let the agent decide)
        :param citation_style: "IEEE", "APA" or "Harvard" (optional, chosen from the field if empty)
        :param depth: "technical" for specialists who want architectures, methods and detailed results, or "general" (optional, chosen from the audience if empty)
        """
        async def status(text: str, done: bool = False):
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": text, "done": done}})

        slide_count = whole_number(slides)   # models send 12, "12" or "12.0"; Open WebUI cannot turn "12.0" into an int
        if not self.valves.key:
            return "The PPT-Agent tool has no key yet: paste the key from PPT-Agent/serve.key into the tool's settings."
        headers = {"Authorization": f"Bearer {self.valves.key}"}
        base = self.valves.service_url.rstrip("/")
        timeout = aiohttp.ClientTimeout(total=120)

        async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
            # 1. ask for the deck
            try:
                async with session.post(f"{base}/decks", json={"topic": topic, "audience": audience,
                                                              "slides": slide_count, "style": citation_style,
                                                              "depth": depth}) as r:
                    answer = await r.json()
                    if r.status != 202:
                        return f"The deck service refused the request: {answer.get('error')}"
            except aiohttp.ClientError:
                return "The deck service is not running. On the Mac run: cd ~/Documents/PPT-Agent && uv run pptagent serve"
            job_id = answer["id"]

            # 2. follow its progress
            await status("Starting the research...")
            started, last = time.time(), ""
            while True:
                await asyncio.sleep(POLL_SECONDS)
                async with session.get(f"{base}/decks/{job_id}") as r:
                    job = await r.json()
                if job["status"] in ("done", "failed"):
                    break
                line = progress([l.strip() for l in job["log"]])
                if job["status"] == "queued":
                    line = "Waiting for the deck before this one to finish..."
                if line and line != last:
                    await status(f"{line} ({job['minutes']} min)")
                    last = line
                if time.time() - started > GIVE_UP_MINUTES * 60:
                    await status("Stopped waiting", done=True)
                    return f"The deck is taking over {GIVE_UP_MINUTES} minutes; it keeps going on the Mac (job {job_id})."

            if job["status"] == "failed":
                await status("The deck could not be made", done=True)
                return "The deck could not be made. The last lines of its log:\n" + "\n".join(job["log"][-8:])

            # 3. fetch the .pptx and put it in the chat
            async with session.get(f"{base}/decks/{job_id}/file") as r:
                data = await r.read()
                name = r.headers.get("Content-Disposition", "").split('filename="')[-1].rstrip('"') or "deck.pptx"

        url = await self.attach(data, name, __user__, __request__)
        await status(f"Deck ready ({job['minutes']} min)", done=True)
        if url and __event_emitter__:
            await __event_emitter__({"type": "files", "data": {"files": [
                {"type": "file", "id": url.split("/")[-2], "name": name, "url": url, "size": len(data),
                 "content_type": "application/vnd.openxmlformats-officedocument.presentationml.presentation"}]}})
        review = "Its fact-check and layout review is saved next to the deck on the Mac (review.md)."
        if url:
            return (f"The presentation is ready: [Download {name}]({url}). {review} "
                    f"Tell the user it is ready and give them this download link.")
        return (f"The presentation is ready but could not be attached to the chat; it is saved on the Mac at "
                f"{job['deck']}. {review}")

    async def attach(self, data: bytes, name: str, user: dict, request) -> str:
        """Store the .pptx as an Open WebUI file owned by this user; its download link, or "" if that fails."""
        try:
            from fastapi import UploadFile
            from open_webui.models.users import Users
            from open_webui.routers.files import upload_file_handler

            owner = await Users.get_user_by_id(user["id"])
            upload = UploadFile(file=io.BytesIO(data), filename=name, headers={
                "content-type": "application/vnd.openxmlformats-officedocument.presentationml.presentation"})
            stored = await upload_file_handler(request, file=upload, metadata={}, process=False, user=owner)
            return request.app.url_path_for("get_file_content_by_id", id=stored.id)
        except Exception:
            return ""
