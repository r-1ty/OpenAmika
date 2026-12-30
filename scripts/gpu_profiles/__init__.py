"""GPU deployment profile definitions used by ``scripts/gpu_profile.py``."""
from .models import Profile, Target
from .registry import (
    MANAGED_ENV_KEYS,
    PROFILES,
    TARGETS,
    apply_profiles,
    profile_names,
    recommend,
    sync_commands,
    validate_registry,
)

__all__ = [
    "MANAGED_ENV_KEYS",
    "PROFILES",
    "TARGETS",
    "Profile",
    "Target",
    "apply_profiles",
    "profile_names",
    "recommend",
    "sync_commands",
    "validate_registry",
]
