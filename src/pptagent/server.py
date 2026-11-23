"""
A small local service so other apps (Open WebUI) can ask for decks.

    uv run pptagent serve            # listens on 127.0.0.1:8765

Each request runs `pptagent make` in the background, exactly as in the terminal, one deck at
a time. There is no one at a terminal to answer the privacy question, so a topic with personal
details is stopped and the caller is told what was found.

Only this Mac can reach the service (Docker's host.docker.internal also arrives as this Mac),
and every request must carry the secret key from serve.key (created on first start).

    POST /decks              {"topic": "...", "audience": "...", "slides": 12, "style": "APA", "depth": "technical"}
                             -> {"id": "..."}
    GET  /decks/<id>         -> {"status": "queued|running|done|failed", "log": [...], ...}
    GET  /decks/<id>/file    -> the .pptx
"""
from __future__ import annotations

import json
import queue
import re
import secrets
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
KEY_FILE = PROJECT / "serve.key"
LOG_LINES_SHOWN = 40
STYLES = ("IEEE", "APA", "Harvard")
REPEAT_MINUTES = 10   # the same request again within this time gets the same deck


@dataclass
class Job:
    id: str
    topic: str
    audience: str
    slides: int
    style: str
    depth: str = ""         # "technical", "general", or "" to let the planner choose
    status: str = "queued"
    log: list[str] = field(default_factory=list)
    deck: str = ""          # path of the finished .pptx
    started: float = 0.0
    finished: float = 0.0

    def summary(self) -> dict:
        return {"id": self.id, "topic": self.topic, "status": self.status, "log": self.log[-LOG_LINES_SHOWN:],
                "deck": self.deck, "minutes": round(((self.finished or time.time()) - self.started) / 60, 1)
                if self.started else 0}


def load_key() -> str:
    """The secret every request must send; made once and kept in serve.key (not in git)."""
    if not KEY_FILE.exists():
        KEY_FILE.write_text(secrets.token_urlsafe(32))
        KEY_FILE.chmod(0o600)
    return KEY_FILE.read_text().strip()


class DeckService:
    """Keeps the jobs and works through them one at a time."""

    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.waiting: queue.Queue[Job] = queue.Queue()
        threading.Thread(target=self.work, daemon=True).start()

    def add(self, topic: str, audience: str = "", slides: int = 0, style: str = "", depth: str = "") -> Job:
        """A new job, or the same request's job if it is waiting, running or finished in the last
        REPEAT_MINUTES (a chat model that calls the tool again and again must not start many decks)."""
        for job in self.jobs.values():
            same = (job.topic, job.audience, job.slides, job.style, job.depth) == (topic, audience, slides, style, depth)
            recent = job.status in ("queued", "running") or (
                job.status == "done" and time.time() - job.finished < REPEAT_MINUTES * 60)
            if same and recent:
                return job
        job = Job(uuid.uuid4().hex[:12], topic, audience, slides, style, depth)
        self.jobs[job.id] = job
        self.waiting.put(job)
        return job

    def work(self) -> None:
        while True:
            job = self.waiting.get()
            self.run(job)

    def run(self, job: Job) -> None:
        """Run `pptagent make` for the job and keep its output as the job's log."""
        job.status, job.started = "running", time.time()
        command = ["uv", "run", "pptagent", "make", job.topic]
        if job.audience:
            command += ["--audience", job.audience]
        if job.slides:
            command += ["--slides", str(job.slides)]
        if job.style in STYLES:
            command += ["--style", job.style]
        if job.depth in ("general", "technical"):
            command += ["--depth", job.depth]
        process = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            line = line.rstrip()
            if line and not line.lstrip().startswith(("Building", "Built", "Installed", "Uninstalled")):
                job.log.append(line)
            found = re.match(r"\s*Deck:\s*(.+\.pptx)\s*$", line)
            if found:
                job.deck = str(PROJECT / found.group(1))   # the path may be relative
        process.wait()
        job.finished = time.time()
        job.status = "done" if process.returncode == 0 and job.deck and Path(job.deck).exists() else "failed"


def make_handler(service: DeckService, key: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):   # keep the terminal quiet; jobs have their own logs
            pass

        def send_json(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def allowed(self) -> bool:
            if secrets.compare_digest(self.headers.get("Authorization", ""), f"Bearer {key}"):
                return True
            self.send_json(401, {"error": "missing or wrong key (see serve.key)"})
            return False

        def do_POST(self):
            if not self.allowed():
                return
            if self.path.rstrip("/") != "/decks":
                return self.send_json(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                topic = str(body["topic"]).strip()
            except (ValueError, KeyError):
                return self.send_json(400, {"error": 'send JSON with at least {"topic": "..."}'})
            if not topic:
                return self.send_json(400, {"error": "the topic is empty"})
            slides = int(body.get("slides") or 0)
            job = service.add(topic, str(body.get("audience") or ""), slides if 5 <= slides <= 30 else 0,
                              str(body.get("style") or ""), str(body.get("depth") or "").lower())
            self.send_json(202, {"id": job.id})

        def do_GET(self):
            if not self.allowed():
                return
            parts = self.path.strip("/").split("/")
            job = service.jobs.get(parts[1]) if len(parts) >= 2 and parts[0] == "decks" else None
            if job is None:
                return self.send_json(404, {"error": "no such deck"})
            if len(parts) == 2:
                return self.send_json(200, job.summary())
            if len(parts) == 3 and parts[2] == "file" and job.status == "done":
                data = Path(job.deck).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.presentationml.presentation")
                self.send_header("Content-Disposition", f'attachment; filename="{Path(job.deck).parent.name}.pptx"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_json(404, {"error": "no file yet"})

    return Handler


def serve(port: int = 8765) -> None:
    key = load_key()
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(DeckService(), key))
    print(f"Deck service on http://127.0.0.1:{port} (from Docker: http://host.docker.internal:{port})")
    print(f"Key: in {KEY_FILE} (paste it into the Open WebUI tool's settings)")
    server.serve_forever()
