"""Declarative deployment/GPU profiles for split services."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Profile:
    name: str
    service: str
    extra: str
    hardware: str
    summary: str
    env: dict[str, str]
    engine_profile: str | None = None

    def rendered_env(self) -> dict[str, str]:
        out: dict[str, str] = {}
        if self.engine_profile:
            out[f"{self.service.upper()}_PROFILE"] = self.engine_profile
        out.update(self.env)
        return out


@dataclass(frozen=True)
class Target:
    """One hardware detection rule; ``profiles`` maps service name to deployment profile name."""

    name: str
    profiles: dict[str, str] = field(default_factory=dict)
    nvidia_min_cap: float | None = None
    nvidia_max_cap: float | None = None
    min_memory_gb: float | None = None
    max_memory_gb: float | None = None
    vulkan: bool | None = None
