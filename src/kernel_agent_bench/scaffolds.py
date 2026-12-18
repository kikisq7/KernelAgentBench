"""Agent scaffolds layered on a direct-API model (today: KDA on Claude).

A scaffold changes only what the coding agent sees in one turn: extra skills in
its workspace and a wrapped prompt. The trial loop around it (public checks,
packaging, H200 or local evaluation, candidate selection, feedback) is the same
as for every other model, so scaffolded and plain arms are scored identically.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Literal

from .config import project_root
from .schemas import EvaluationConfig, LanguageTarget

Scaffold = Literal["", "kda"]

# NVlabs Kernel Design Agents: prompts/basic-flow.md plus two generic skills.
# scripts/fetch_kda.sh checks them out at pinned commits.
KDA_SKILLS = ("KernelWiki", "ncu-report-skill")
# The KDA evidence directory. It is carried from one agent turn to the next.
KDA_NOTES = "kda"
_SKIP = shutil.ignore_patterns(".git", ".github", "__pycache__", "tests")


def kda_dir() -> Path:
    override = (os.environ.get("KAB_KDA_DIR") or "").strip()
    root = Path(override) if override else project_root() / ".kernel-agent-bench/tools/kda"
    required = [root / "prompts/basic-flow.md"]
    required += [root / "skills" / name / "SKILL.md" for name in KDA_SKILLS]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(
            "KDA is not checked out. Run scripts/fetch_kda.sh or set KAB_KDA_DIR. "
            f"Missing: {', '.join(missing)}"
        )
    return root


def prepare_kda_workspace(workspace: Path, previous: Path | None) -> None:
    """Copy KDA's skills into the workspace and carry the previous turn's notes."""
    root = kda_dir()
    skills = workspace / ".claude" / "skills"
    skills.mkdir(parents=True, exist_ok=True)
    for name in KDA_SKILLS:
        # A copy, not a symlink: the agent runs with permissions bypassed.
        shutil.copytree(root / "skills" / name, skills / name, ignore=_SKIP)
    notes = workspace / KDA_NOTES
    if previous is not None and (previous / KDA_NOTES).is_dir():
        shutil.copytree(previous / KDA_NOTES, notes, symlinks=False)
    (notes / "docs").mkdir(parents=True, exist_ok=True)


def _shapes(shapes: list[tuple[int, ...]]) -> str:
    return ", ".join("x".join(str(dim) for dim in shape) for shape in shapes)


def kda_prompt(
    task_prompt: str,
    target: LanguageTarget,
    evaluation: EvaluationConfig,
    *,
    task_name: str,
    first_turn: bool,
) -> str:
    """KDA's basic-flow prompt with its Task Contract filled in from the study."""
    flow = (kda_dir() / "prompts/basic-flow.md").read_text(encoding="utf-8")
    editable = ", ".join(f"`{path}`" for path in target.editable_paths)
    where = (
        "on this machine's CPU"
        if target.evaluate_locally
        else "by the harness on an NVIDIA H200 after your turn; no GPU is attached here"
    )
    contract = {
        "Task name": f"`{task_name}` ({target.id}, backend {target.backend})",
        "Objective": "a faster candidate than the supplied baseline, as described in "
        "the task brief below",
        "Correctness requirements": (
            f"match the baseline within atol={evaluation.atol:g}, rtol={evaluation.rtol:g} "
            f"for {', '.join(evaluation.correctness_dtypes)} on shapes "
            f"{_shapes(evaluation.correctness_shapes)}"
        ),
        "Performance or quality target": (
            f"lower time than the baseline on shapes {_shapes(evaluation.performance_shapes)} "
            f"(geometric-mean speedup), timed {where}"
        ),
        "Allowed implementation approaches": f"edit only {editable}; every other file is "
        "discarded after your turn",
        "Validation command": f"`{target.public_test_command}`",
        "Evaluation command": "none in this workspace; the harness evaluates your candidate "
        "after the turn and returns the result in the next turn's prompt",
        "Promotion criteria": (
            "the harness keeps the candidate if it passes every correctness case and its "
            "geometric-mean speedup over the baseline is at least 1.0 and higher than the "
            "best earlier candidate's"
        ),
    }
    lines = flow.splitlines()
    for index, line in enumerate(lines):
        for field, value in contract.items():
            if line.startswith(f"- {field}:"):
                lines[index] = f"- {field}: {value}"
    unfilled = [line for line in lines if "<fill in" in line]
    if unfilled:
        raise RuntimeError(f"KDA basic-flow.md has contract fields we did not fill: {unfilled}")
    flow = "\n".join(lines).replace("`docs/", f"`{KDA_NOTES}/docs/")
    turn_note = (
        f"Keep KDA evidence under `{KDA_NOTES}/`: the draft and plan in `{KDA_NOTES}/docs/`, "
        f"candidate results in `{KDA_NOTES}/candidates.jsonl`. That directory is the only "
        "thing besides the editable files that carries over to your next turn."
    )
    if not first_turn:
        turn_note += (
            f" This is a later turn: read `{KDA_NOTES}/` first, then update the draft "
            "with the previous evaluation below before editing."
        )
    return f"{flow}\n\n## Workspace Notes\n\n{turn_note}\n\n## Task Brief\n\n{task_prompt}"
