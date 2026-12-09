from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Settings:
    root: Path                  # folder holding config.yaml
    cfg: dict                   # parsed config.yaml
    env: dict                   # environment + .env
    profile_text: str           # contents of profile.md

    @property
    def db_path(self) -> Path:
        p = Path((self.cfg.get("storage") or {}).get("db_path", "data/talash.db"))
        return p if p.is_absolute() else self.root / p

    @property
    def scoring(self) -> dict:
        return self.cfg.get("scoring") or {}


def _env_value(raw: str) -> str:
    """'abc' / "abc" / abc # comment → abc. A # inside quotes, or with no space
    before it, is part of the value."""
    v = raw.strip()
    if v[:1] in ("'", '"'):
        end = v.find(v[0], 1)
        if end != -1:
            return v[1:end]
    return re.split(r"\s+#", v, maxsplit=1)[0].strip()


def _load_dotenv(path: Path) -> dict:
    """Minimal .env reader (KEY=value, # comments, inline # comments, optional quotes)."""
    out: dict = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = _env_value(v)
    return out


def load_settings(config_path: str | os.PathLike = "config.yaml") -> Settings:
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise SystemExit(f"Config not found: {config_path}")
    root = config_path.parent
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    env = {**_load_dotenv(root / ".env"), **os.environ}  # real env vars win

    profile_file = root / (cfg.get("candidate") or {}).get("profile_file", "profile.md")
    profile_text = profile_file.read_text(encoding="utf-8") if profile_file.exists() else ""
    if not profile_text.strip():
        raise SystemExit(f"Profile is empty or missing: {profile_file}. The LLM scores jobs against it: "
                         "copy profile.example.md to profile.md and describe yourself.")
    return Settings(root=root, cfg=cfg, env=env, profile_text=profile_text)
