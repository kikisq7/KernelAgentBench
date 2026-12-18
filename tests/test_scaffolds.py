from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_framework import JULIA_CORRECTNESS_CASES, _git

from kernel_agent_bench.config import canonical_hash
from kernel_agent_bench.graph import TrialGraph
from kernel_agent_bench.models import AgentRun, resolve_configured_models
from kernel_agent_bench.schemas import (
    Budgets,
    CandidateManifest,
    EvaluationConfig,
    EvaluationResult,
    LanguageTarget,
    ModelSelector,
    OrcdConfig,
    StudyConfig,
    TokenRecord,
)

BASIC_FLOW = """# Kernel Design Agents Basic Flow Prompt

## Task Contract

- Task name: `<fill in>`
- Objective: `<fill in the user-facing goal>`
- Correctness requirements: `<fill in required behavior, tolerances, or invariants>`
- Performance or quality target: `<fill in measurable target if any>`
- Allowed implementation approaches: `<fill in languages, libraries, APIs, or constraints>`
- Validation command: `<fill in the command that proves correctness>`
- Evaluation command: `<fill in the command that measures the target, if different>`
- Promotion criteria: `<fill in what must be true before a candidate is accepted>`

4. Write an implementation-plan draft to `docs/draft.md`.
"""


def _opus(alias: str, scaffold: str = "") -> ModelSelector:
    return ModelSelector(
        alias=alias,
        match="^claude-opus-5-5$",
        provider="anthropic",
        model_id="claude-opus-5-5",
        effort="high",
        scaffold=scaffold,  # type: ignore[arg-type]
    )


@pytest.fixture
def kda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "kda"
    (root / "prompts").mkdir(parents=True)
    (root / "prompts" / "basic-flow.md").write_text(BASIC_FLOW, encoding="utf-8")
    for name in ("KernelWiki", "ncu-report-skill"):
        (root / "skills" / name).mkdir(parents=True)
        (root / "skills" / name / "SKILL.md").write_text(f"---\nname: {name}\n---\n")
    monkeypatch.setenv("KAB_KDA_DIR", str(root))
    return root


def test_scaffold_is_claude_only_and_may_share_a_model_id() -> None:
    with pytest.raises(ValueError, match="Claude only"):
        ModelSelector(alias="k", match="^k$", scaffold="kda")  # type: ignore[arg-type]
    plain, kda = _opus("opus-5.5"), _opus("kda-opus-5.5", "kda")
    resolved = resolve_configured_models([plain, kda], [])
    assert resolved == {"opus-5.5": "claude-opus-5-5", "kda-opus-5.5": "claude-opus-5-5"}
    with pytest.raises(ValueError, match="duplicate"):
        resolve_configured_models([plain, _opus("opus-again")], [])


def test_kda_turns_share_the_trial_loop(tmp_path: Path, kda: Path) -> None:
    del kda
    repository = tmp_path / "repo"
    project = repository / "KernelAgentBench"
    candidate = project / "kernels" / "ka" / "candidate.jl"
    candidate.parent.mkdir(parents=True)
    (project / "prompts").mkdir()
    candidate.write_text("baseline = true\n", encoding="utf-8")
    (project / "prompts" / "task.md").write_text("optimize the QR", encoding="utf-8")
    (project / ".gitignore").write_text(
        ".kernel-agent-bench/\ncandidates/\nresults/\n", encoding="utf-8"
    )
    _git(repository, "init")
    _git(repository, "config", "user.email", "test@example.com")
    _git(repository, "config", "user.name", "Test")
    _git(repository, "add", ".")
    _git(repository, "commit", "-m", "baseline")

    study = StudyConfig(
        study_id="s",
        task_version="qr-test",
        seed=1,
        replicates=1,
        trace_content=False,
        models=[_opus("kda-opus-5.5", "kda")],
        languages=[
            LanguageTarget(
                id="julia-ka",
                backend="ka",
                editable_paths=["kernels/ka/candidate.jl"],
                workspace_paths=["kernels/ka", "prompts/task.md"],
                public_test_command="true",
                prompt_path="prompts/task.md",
            )
        ],
        budgets=Budgets(
            max_agent_iterations=2,
            max_h200_evaluations=2,
            max_total_tokens=1000,
            max_wall_seconds=60,
            no_improvement_streak_to_stop=5,
        ),
        evaluation=EvaluationConfig(
            correctness_shapes=[(5, 5)],
            performance_shapes=[(8, 8)],
            steps=1,
            warmups=0,
            repetitions=1,
            atol=1e-5,
            rtol=1e-4,
            max_regression_fraction=0.03,
            min_relative_improvement=0.05,
        ),
    )
    prompts: list[str] = []

    def runner(model_id: str, workspace: Path, prompt: str, *, scaffold: str) -> AgentRun:
        assert (model_id, scaffold) == ("claude-opus-5-5", "kda")
        assert (workspace / ".claude/skills/KernelWiki/SKILL.md").is_file()
        assert (workspace / ".claude/skills/ncu-report-skill/SKILL.md").is_file()
        draft = workspace / "kda" / "docs" / "draft.md"
        if prompts:
            assert draft.read_text(encoding="utf-8") == "turn 1 draft\n"
        draft.write_text(f"turn {len(prompts) + 1} draft\n", encoding="utf-8")
        prompts.append(prompt)
        (workspace / "kernels/ka/candidate.jl").write_text(
            f"turn = {len(prompts)}\n", encoding="utf-8"
        )
        return AgentRun(
            status="finished",
            agent_id="a",
            run_id=f"r{len(prompts)}",
            response="ok",
            usage=TokenRecord(input_tokens=3, output_tokens=2, total_tokens=5),
            cost=None,
        )

    def evaluate(orcd: OrcdConfig, bundle: Path, local_project: Path) -> Path:
        del orcd
        manifest = CandidateManifest.model_validate_json(
            (bundle / "manifest.json").read_text(encoding="utf-8")
        )
        # Only the editable file is packaged, never the KDA notes or skills.
        assert not list(bundle.rglob("draft.md"))
        assert not list(bundle.rglob("SKILL.md"))
        result = EvaluationResult(
            candidate_id=manifest.candidate_id,
            language="julia-ka",
            evaluator_version="test",
            correctness_cases=JULIA_CORRECTNESS_CASES,
            status="passed",
            correct=True,
            workloads=[],
            geometric_mean_speedup=1.5,
        )
        path = local_project / "results" / f"{manifest.candidate_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result.model_dump_json(), encoding="utf-8")
        return path

    orcd = OrcdConfig(
        scratch_root="/scratch/user",
        ssh_host="h",
        ssh_user="u",
        remote_project="/home/u/KernelAgentBench",
        auto_evaluate=True,
    )
    graph = TrialGraph(project, model_runner=runner, evaluate_runner=evaluate)
    try:
        finished = graph.start(
            study=study,
            study_hash=canonical_hash(study),
            trial_id="trial-kda",
            model_alias="kda-opus-5.5",
            resolved_model_id="claude-opus-5-5",
            language="julia-ka",
            replicate=1,
            orcd=orcd,
        )
    finally:
        graph.close()
    assert finished["status"] == "finished"
    assert finished["h200_evaluations"] == 2
    assert len(prompts) == 2
    first, second = prompts
    assert "<fill in" not in first
    assert "- Validation command: `true`" in first
    assert "`kda/docs/draft.md`" in first and "`docs/draft.md`" not in first
    assert first.index("## Task Contract") < first.index("## Task Brief\n\noptimize the QR")
    assert "This is a later turn" in second and "Previous evaluation:" in second
    assert json.dumps(1.5) in second
