# PPT-Agent

A local research agent that turns a topic into a cited PowerPoint deck. The AI models run on
this Mac (Ollama); only cleaned-up search queries and source downloads go to the internet.

Status: **M1** (foundation), **M2** (research with citations), **M3** (slides and .pptx) and
**M4** (charts, diagrams, licensed photos), **M5** (labelled AI illustrations, picture
editing) and **M6** (independent fact-check, visual review, review.md) are done. `pptagent make "topic"` goes from a topic to a cited deck in about 8 minutes.

## Hardware

Built and tested on:

| | |
|---|---|
| Computer | Mac Studio (2026) |
| Chip | Apple M5 Max |
| CPU | 18 cores (6 Super + 12 Performance) |
| GPU | 40 cores (Metal) |
| Memory | 48 GB unified memory |
| OS | macOS 27 |

All AI models run locally on this machine. A Mac with less memory works with smaller models.

## Setup

```bash
./searxng.sh start          # private web search (Docker), reachable only from this Mac
./install-tools.sh          # D2 (diagrams) and mflux + Z-Image-Turbo (AI illustrations), into tools/
uv run pptagent check       # checks models, privacy filter and network rules
```

## Commands

```bash
uv run pptagent make "topic" [--audience "..."] [--slides 12] [--style IEEE|APA|Harvard]
                                      # research + write + build -> output/<title>-<date>/deck.pptx
uv run pptagent research "topic" [same options]   # research only -> factsheet.md
uv run pptagent build <run folder> [--rewrite]    # deck.pptx from earlier research (deck.json is reused)
                                      # make and build fact-check and review the slides; --no-review skips that
uv run pptagent serve                 # deck service for Open WebUI (see below)
uv run pptagent evaluate [--only N]   # the test set: make and score decks for eval/topics.toml
uv run pptagent evaluate --score <run folder>     # score one finished run
uv run pptagent check                 # is everything ready?
uv run pptagent privacy "some text"   # what the privacy filter finds, and what would be sent
uv run pptagent audit                 # every request that has left this Mac
uv run pptagent purge [--logs]        # delete downloaded pages (and the audit log)
uv run pytest                         # tests (no network or models needed)
```

## Using it from Open WebUI (and your phone)

1. On the Mac, start the deck service and leave it running:
   `uv run pptagent serve`. It listens only on this Mac (port 8765); the first start makes a
   secret key in `serve.key`.
2. In Open WebUI: **Workspace → Tools → +**, paste all of `openwebui/ppt_agent_tool.py`, save.
3. Open the tool's settings (gear icon) and paste the key from `serve.key`.
4. In a chat, turn the PPT-Agent tool on (the **+** / tools button under the message box) and ask,
   e.g. "Make a presentation on microplastics in drinking water for the general public".
   Progress shows above the answer; the finished `.pptx` comes back as a download link.
   One deck is made at a time; others wait their turn. Works from the phone over Tailscale too.

A topic containing personal details is stopped (there is no one at a terminal to ask).

## How the code fits together

```
config.toml ──► config.py ──► cfg   (every other module receives cfg)

                 llm.py       local models only (Ollama on localhost)
                   │            role -> model, one big model loaded at a time
                   ▼
privacy.py ◄── uses a model (privacy.model_role) for what patterns miss
   │            patterns for emails, phones, IDs, "my patient <Name>", ...
   ▼
egress.py      the ONLY way to the internet
                 rules: https only · blocklist · allowed APIs or search-result URLs only
                        · public addresses only · personal details removed · audit log
```

### The research step (M2)

```
pptagent research "topic"
  privacy check   cli.privacy_step       personal details? ask: remove / keep / stop
  plan            plan.make_plan         lead model: title, audience, sections, 4-8 questions,
                                         field -> citation style (IEEE / APA / Harvard)
  for each question                      research.run_research
    queries       research.write_queries clerk model: 2 web + 1 scholarly query
    search        research.search_web    SearXNG (one query limited to the past year)
                  research.search_papers OpenAlex, papers from the last 5 years
    rank          sources.tier_for       1 journals/official, 2 academic, 3 news, 4 other
    read          reading.read_web_source  readable text only, cached in cache/
    facts         facts.extract_facts    reader model: claim + exact quote;
                                         quotes not found word-for-word are dropped
  gaps            research.review_coverage  lead model: up to 4 more searches
  save            report.save_run        plan.json, sources.json, evidence.json, factsheet.md
                  citations.reference    reference list in the chosen style
```

| File | Read it to learn |
|---|---|
| `config.toml` | which model does which job, which websites are allowed or blocked |
| `src/pptagent/config.py` | how settings are loaded (`cfg.egress.api_hosts`, `cfg.paths.logs`, ...) |
| `src/pptagent/privacy.py` | each personal-detail pattern, with an example of what it catches |
| `src/pptagent/egress.py` | the five network rules, in the order they are checked |
| `src/pptagent/llm.py` | how a role becomes a model call, and how structured answers are checked |
| `src/pptagent/plan.py` | what the plan contains, and the field -> citation style rule |
| `src/pptagent/sources.py` | the trust tiers and which sites are in each |
| `src/pptagent/research.py` | the research loop, step by step |
| `src/pptagent/reading.py` | how a page or PDF becomes clean text |
| `src/pptagent/facts.py` | how facts are extracted and why each needs an exact quote |
| `src/pptagent/citations.py` | IEEE, APA and Harvard formatting |
| `src/pptagent/report.py` | what goes into each output file |
| `src/pptagent/slides.py` | the slide spec: every slide kind and its rules |
| `src/pptagent/theme.py` | the look: fonts, colours, sizes |
| `src/pptagent/writer.py` | how the lead model writes each section's slides |
| `src/pptagent/builder.py` | how a slide spec becomes PowerPoint slides |
| `src/pptagent/charts.py` | editable charts, and range charts drawn as images |
| `src/pptagent/diagrams.py` | diagrams drawn with D2 |
| `src/pptagent/images.py` | finding free-licence photos, checking them, removing hidden data |
| `src/pptagent/illustrations.py` | AI illustrations made locally, checked for text, always labelled |
| `src/pptagent/editing.py` | cropping pictures to fill their space |
| `src/pptagent/factcheck.py` | the independent fact-check of every claim, and how fixes are made |
| `src/pptagent/review.py` | rendering slides (PowerPoint, or Keynote), the visual review, review.md |
| `src/pptagent/cli.py` | the commands above |
| `tests/` | what each guarantee is tested against |

## Model roles

| Role | Model | Job |
|---|---|---|
| clerk | lfm3:1.7b | search queries, captions (stays loaded) |
| reader | ornith | pulls facts out of each source; privacy check (stays loaded) |
| lead | flint | plans, researches, writes slides and chart code |
| eyes | qwen3.8 | checks images and finished slides (vision) |
| checker | ornith-1.5:35b | independent fact-check |

Change a model in `config.toml`; no code changes needed.
