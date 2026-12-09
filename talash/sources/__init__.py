from __future__ import annotations

import httpx

from .aggregators import Adzuna, JSearch, RemoteOK, Remotive
from .ats import Ashby, Greenhouse, Lever
from .base import Source, make_client
from .internshala import Internshala
from .jobspy_source import JobSpySource

SOURCE_CLASSES: dict[str, type[Source]] = {
    "jobspy": JobSpySource,
    "greenhouse": Greenhouse,
    "lever": Lever,
    "ashby": Ashby,
    "adzuna": Adzuna,
    "jsearch": JSearch,
    "remotive": Remotive,
    "remoteok": RemoteOK,
    "internshala": Internshala,
}


def build_sources(sources_cfg: dict, client: httpx.Client, env: dict,
                  only: list[str] | None = None) -> list[Source]:
    """One instance per source named in config.yaml. A source listed with an empty
    body (`remotive:`) runs with its defaults rather than being skipped."""
    sources_cfg = sources_cfg or {}
    out = []
    for name, cls in SOURCE_CLASSES.items():
        if only and name not in only:
            continue
        if name not in sources_cfg:
            continue
        out.append(cls(sources_cfg.get(name) or {}, client, env))
    return out


__all__ = ["SOURCE_CLASSES", "Source", "build_sources", "make_client"]
