"""
Reads config.toml into a Config object.

Each section of config.toml becomes one attribute:

    [models]   ->  cfg.models["lead"]        == "flint:latest"
                   cfg.resident              == ["clerk", "reader"]
    [ollama]   ->  cfg.ollama.url
    [search]   ->  cfg.search.searxng
    [egress]   ->  cfg.egress.api_hosts, cfg.egress.blocked_hosts, ...
    [privacy]  ->  cfg.privacy.on_pii
    [paths]    ->  cfg.paths.logs            (an absolute folder path)
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROLES = ["clerk", "reader", "lead", "eyes", "checker", "expert"]
PII_ACTIONS = ["ask", "redact", "stop"]

# config.toml at the top of the project (two folders up from this file)
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config.toml"


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class OllamaSettings:
    url: str
    context: int
    timeout: float
    max_tokens: int
    json_in_prompt: list[str]


@dataclass(frozen=True)
class SearchSettings:
    searxng: str


@dataclass(frozen=True)
class EgressSettings:
    api_hosts: list[str]
    blocked_hosts: list[str]
    max_bytes: int
    timeout: float
    user_agent: str


@dataclass(frozen=True)
class PrivacySettings:
    llm_check: bool
    model_role: str
    on_pii: str


@dataclass(frozen=True)
class Paths:
    output: Path
    cache: Path
    logs: Path


@dataclass(frozen=True)
class Config:
    models: dict[str, str]  # role -> model name
    resident: list[str]     # roles whose models stay loaded
    ollama: OllamaSettings
    search: SearchSettings
    egress: EgressSettings
    privacy: PrivacySettings
    paths: Paths


def load(path: Path | None = None) -> Config:
    """Read the config file: the given path, else $PPTAGENT_CONFIG, else the project's config.toml."""
    if path is None:
        path = Path(os.environ.get("PPTAGENT_CONFIG", DEFAULT_CONFIG))
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")

    raw = tomllib.loads(path.read_text())
    try:
        cfg = _build(raw, folder=path.parent)
    except KeyError as missing:
        raise ConfigError(f"{path}: missing setting {missing}") from None

    _validate(cfg, path)
    return cfg


def _build(raw: dict, folder: Path) -> Config:
    models = raw["models"]
    ollama = raw["ollama"]
    egress = raw["egress"]
    privacy = raw["privacy"]
    paths = raw["paths"]

    return Config(
        models={role: models[role] for role in ROLES},
        resident=list(models.get("resident", [])),
        ollama=OllamaSettings(
            url=ollama["url"].rstrip("/"),
            context=int(ollama["context"]),
            timeout=float(ollama["timeout"]),
            max_tokens=int(ollama.get("max_tokens", 8192)),
            json_in_prompt=list(ollama.get("json_in_prompt", [])),
        ),
        search=SearchSettings(searxng=raw["search"]["searxng"].rstrip("/")),
        egress=EgressSettings(
            api_hosts=[host.lower() for host in egress["api_hosts"]],
            blocked_hosts=[host.lower() for host in egress["blocked_hosts"]],
            max_bytes=int(egress["max_bytes"]),
            timeout=float(egress["timeout"]),
            user_agent=egress["user_agent"],
        ),
        privacy=PrivacySettings(
            llm_check=bool(privacy["llm_check"]),
            model_role=privacy.get("model_role", "clerk"),
            on_pii=privacy["on_pii"],
        ),
        paths=Paths(
            output=folder / paths["output"],
            cache=folder / paths["cache"],
            logs=folder / paths["logs"],
        ),
    )


def _validate(cfg: Config, path: Path) -> None:
    for role in cfg.resident:
        if role not in ROLES:
            raise ConfigError(f"{path}: unknown role {role!r} in models.resident (roles: {ROLES})")
    if cfg.privacy.model_role not in ROLES:
        raise ConfigError(f"{path}: privacy.model_role must be one of {ROLES}")
    if cfg.privacy.on_pii not in PII_ACTIONS:
        raise ConfigError(f"{path}: privacy.on_pii must be one of {PII_ACTIONS}")
