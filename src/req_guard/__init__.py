"""ReqGuard: Hybrid Static Requirements Verification Agent (ISO/IEC/IEEE 29148:2018 & IEEE 830-1998)."""

from __future__ import annotations

import subprocess
from pathlib import Path

__version__ = "1.0.0"


def get_agent_version() -> str:
    """Return semantic version + short git commit hash if inside a git repository."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=repo_root,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            .strip()
        )
        if commit:
            return f"v{__version__} ({commit})"
    except Exception:
        pass
    return f"v{__version__}"
