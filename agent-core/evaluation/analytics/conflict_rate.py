"""Compute conflict rate between CLIP and causal scene predictions."""

from __future__ import annotations

import json
import pathlib
import re
import sys
from typing import Dict


INDOOR = {
    "office workspace",
    "home office",
    "library",
    "bedroom",
    "living room",
    "kitchen",
    "meeting room",
    "open-plan office",
}
OUTDOOR = {
    "outdoor park",
    "outdoor sports",
    "street/sidewalk",
    "track and field",
}


def _pick(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    return match.group(1).strip().lower() if match else None


def compute_conflict_rate(log_text: str) -> Dict[str, float]:
    """Return aggregated statistics for the indoor/outdoor conflict rate."""
    runs = re.split(r"=+\s*TarsAgent.*Evaluation Report\s*=+", log_text)
    total = 0
    bad = 0
    for run in runs:
        clip_scene = _pick(r"Dominant scene \(CLIP\)\s*:\s*([^\n]+)", run)
        causal_scene = _pick(r"V5:\s*Final scene\s*:\s*([^\s@]+)", run) or _pick(
            r"Causal predictions\s*:\s*([a-zA-Z /-]+)@", run
        )
        if not clip_scene or not causal_scene:
            continue
        total += 1
        if clip_scene in INDOOR and causal_scene in OUTDOOR:
            bad += 1
    rate = bad / (total or 1)
    return {"total_runs": total, "indoor2outdoor_conflicts": bad, "conflict_rate": rate}


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python -m agent_core.evaluation.analytics.conflict_rate path/to/vertical_agent_v5_eval.log"
        )
    log_path = pathlib.Path(sys.argv[1])
    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
    stats = compute_conflict_rate(log_text)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
