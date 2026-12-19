"""Which trained agents a cluster agent meets as bots, so the boards play its games the same way.

Agents continued with `start.sh continue` have "from agents_N" as their job.json name. In training,
30% of their bots play as the finished agents in FINISHED or as the newest copy of an agent from the
same job (hpc/stages.sh, MIX). The boards use the copies hpc/watch.sh keeps in checkpoints/.
"""
import json
import re
from pathlib import Path

CHECKPOINTS = Path(__file__).resolve().parents[2] / "checkpoints"
FINISHED = {"agents_1", "agents_2", "agents_3", "agents_4", "agents_5", "agents_7", "agents_8", "agents_9", "agents_10"}
MIX = 0.3


def _about(folder: Path) -> dict:
    try:
        return json.loads((folder / "job.json").read_text())
    except (OSError, ValueError):
        return {}


def _name(folder: Path) -> str:
    try:
        old = json.loads((CHECKPOINTS / "agent_names.json").read_text())
    except (OSError, ValueError):
        old = {}
    return _about(folder).get("agent") or old.get(folder.name.removeprefix("hpc_job_"), "")


def opponent_models(folder: Path) -> list:
    """Model files this agent's bots play as, or [] if it trains against scripted bots only."""
    if not _about(folder).get("name", "").startswith("from "):
        return []
    job = re.fullmatch(r"hpc_job_(\d+)_\d+", folder.name)
    out = []
    for other in sorted(CHECKPOINTS.glob("hpc_job_*_*")):
        same_job = job and other.name.startswith(f"hpc_job_{job[1]}_")
        if (same_job or _name(other) in FINISHED) and (other / "latest.pt").exists():
            out.append(other / "latest.pt")
    return out
