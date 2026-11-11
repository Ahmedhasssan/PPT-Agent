# PPT-Agent

A local research agent that turns a topic into a cited PowerPoint deck. The AI models run on
this Mac (Ollama); only cleaned-up search queries and source downloads go to the internet.

Status: **M1 (foundation)** is done: settings, model access, privacy filter, network gate.

## Setup

```bash
./searxng.sh start          # private web search (Docker), reachable only from this Mac
uv run pptagent check       # checks models, privacy filter and network rules
```

## Commands

```bash
uv run pptagent check                 # is everything ready?
uv run pptagent privacy "some text"   # what the privacy filter finds, and what would be sent
uv run pptagent audit                 # every request that has left this Mac
uv run pptagent purge [--logs]        # delete downloaded pages (and the audit log)
uv run pytest                         # tests (no network or models needed)
```

## How the code fits together

```
config.toml ──► config.py ──► cfg   (every other module receives cfg)

                 llm.py       local models only (Ollama on localhost)
                   │            role -> model, one big model loaded at a time
                   ▼
privacy.py ◄── uses the "clerk" model for what patterns miss
   │            patterns for emails, phones, IDs, "my patient <Name>", ...
   ▼
egress.py      the ONLY way to the internet
                 rules: https only · blocklist · allowed APIs or search-result URLs only
                        · public addresses only · personal details removed · audit log
```

| File | Read it to learn |
|---|---|
| `config.toml` | which model does which job, which websites are allowed or blocked |
| `src/pptagent/config.py` | how settings are loaded (`cfg.egress.api_hosts`, `cfg.paths.logs`, ...) |
| `src/pptagent/privacy.py` | each personal-detail pattern, with an example of what it catches |
| `src/pptagent/egress.py` | the five network rules, in the order they are checked |
| `src/pptagent/llm.py` | how a role becomes a model call, and how structured answers are checked |
| `src/pptagent/cli.py` | the commands above |
| `tests/` | what each guarantee is tested against |

## Model roles

| Role | Model | Job |
|---|---|---|
| clerk | lfm3:1.7b | privacy check, search queries, captions (stays loaded) |
| reader | ornith | pulls facts out of each source (stays loaded) |
| lead | flint | plans, researches, writes slides and chart code |
| eyes | qwen3.8 | checks images and finished slides (vision) |
| checker | ornith-1.5:35b | independent fact-check |

Change a model in `config.toml`; no code changes needed.
