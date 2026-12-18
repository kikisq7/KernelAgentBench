from __future__ import annotations

import json
import math
import re
import shlex
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict, cast

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .candidates import CandidateManager, Worktree
from .models import AgentRun, run_coding_agent
from .orcd import evaluate_candidate_local, evaluate_candidate_remote
from .records import append_jsonl, sha256_file
from .scaffolds import kda_prompt, prepare_kda_workspace
from .schemas import (
    EvaluationResult,
    LanguageTarget,
    OrcdConfig,
    StudyConfig,
    TokenRecord,
    TrialRecord,
)
from .tracing import add_trace_outputs, trace_span

ModelRunner = Callable[..., AgentRun]
EvaluateRunner = Callable[[OrcdConfig, Path, Path], Path]
LocalEvaluateRunner = Callable[[Path, Path, Path], Path]


class TrialState(TypedDict, total=False):
    study: dict[str, Any]
    study_hash: str
    graph_hash: str
    trial_id: str
    model_alias: str
    resolved_model_id: str
    language: str
    replicate: int
    seed: int
    started_monotonic: float
    baseline_commit: str
    worktree_root: str
    workspace: str
    agent_workspace: str
    status: str
    iteration: int
    h200_evaluations: int
    total_tokens: int
    token_usage: dict[str, Any]
    prompt: str
    response: str
    agent_id: str
    cursor_run_id: str
    billed_cost: dict[str, Any] | None
    public_test: dict[str, Any]
    candidate_id: str
    candidate_bundle: str
    parent_candidate_id: str | None
    evaluation_result_path: str
    evaluation: dict[str, Any]
    incumbent_candidate_id: str | None
    incumbent_speedup: float | None
    no_improvement_streak: int
    first_correct_iteration: int | None
    tokens_to_correctness: int | None
    termination_reason: str | None
    last_feedback: str
    orcd: dict[str, Any] | None
    auto_evaluate: bool
    started_at: float
    agent_seconds: float
    public_check_seconds: float
    evaluation_seconds: float
    evaluation_wall_seconds: float | None
    charged_cents: float



def public_test_argv(command: str) -> list[str]:
    """Run `python3 ...` public tests with the harness interpreter, which has Numba."""
    argv = shlex.split(command)
    if argv and argv[0] in {"python", "python3"}:
        argv[0] = sys.executable
    return argv

def _sum_tokens(current: dict[str, Any], new: TokenRecord) -> TokenRecord:
    previous = TokenRecord.model_validate(current) if current else TokenRecord(disjoint=True)
    return TokenRecord(
        input_tokens=previous.input_tokens + new.input_tokens,
        output_tokens=previous.output_tokens + new.output_tokens,
        cache_read_tokens=previous.cache_read_tokens + new.cache_read_tokens,
        cache_write_tokens=previous.cache_write_tokens + new.cache_write_tokens,
        total_tokens=previous.total_tokens + new.total_tokens,
        reasoning_tokens=(previous.reasoning_tokens or 0) + (new.reasoning_tokens or 0),
        available=previous.available and new.available,
        disjoint=previous.disjoint and new.disjoint,
    )


def _evaluation_for_agent_feedback(evaluation: dict[str, Any]) -> dict[str, Any]:
    """Drop raw timing samples and bulky metadata from prompts; keep scored summaries."""
    slim = dict(evaluation)
    raw_samples = {"baseline_samples_ms", "candidate_samples_ms"}
    slim["workloads"] = [
        {k: v for k, v in workload.items() if k not in raw_samples}
        for workload in slim.get("workloads", [])
    ]
    env = slim.get("environment")
    if isinstance(env, dict):
        slim["environment"] = {
            key: env[key]
            for key in ("backend", "timer", "gpu_name", "julia_threads")
            if key in env
        }
    return slim


def _load_result_json(text: str) -> dict[str, Any]:
    """Read an evaluator result. C++ prints non-finite errors as ``inf`` and ``nan``."""

    def spell_nonfinite(match: re.Match[str]) -> str:
        sign = match.group(2)
        word = {"inf": "Infinity", "nan": "NaN"}[match.group(3)]
        return f"{match.group(1)}{sign}{word}"

    text = re.sub(r"(?<=[:\[,])(\s*)(-?)(inf|nan)\b", spell_nonfinite, text)
    data = json.loads(text, parse_constant=lambda value: float(value))
    if not isinstance(data, dict):
        raise ValueError("evaluation result must be a JSON object")
    return data


class TrialGraph:
    def __init__(
        self,
        project: Path,
        *,
        model_runner: ModelRunner = run_coding_agent,
        evaluate_runner: EvaluateRunner = evaluate_candidate_remote,
        local_evaluate_runner: LocalEvaluateRunner = evaluate_candidate_local,
        checkpoint_path: Path | None = None,
    ) -> None:
        self.project = project.resolve()
        self.manager = CandidateManager(self.project)
        self.model_runner = model_runner
        self.evaluate_runner = evaluate_runner
        self.local_evaluate_runner = local_evaluate_runner
        checkpoint = checkpoint_path or self.project / ".kernel-agent-bench" / "checkpoints.sqlite"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(checkpoint, check_same_thread=False)
        self.checkpointer = SqliteSaver(self.connection)
        self.graph = self._build()

    def close(self) -> None:
        self.connection.close()

    def _build(self) -> Any:
        builder = StateGraph(TrialState)
        builder.add_node("run_agent", self._run_agent)
        builder.add_node("public_checks", self._public_checks)
        builder.add_node("package_candidate", self._package_candidate)
        builder.add_node("evaluate_h200", self._evaluate_h200)
        builder.add_node("ingest_result", self._ingest_result)
        builder.add_node("select_candidate", self._select_candidate)
        builder.add_node("finalize", self._finalize)
        builder.add_conditional_edges(
            START,
            self._route_start,
            {
                "run_agent": "run_agent",
                "ingest_result": "ingest_result",
                "finalize": "finalize",
            },
        )
        builder.add_edge("run_agent", "public_checks")
        builder.add_conditional_edges(
            "public_checks",
            self._route_after_checks,
            {
                "package_candidate": "package_candidate",
                "run_agent": "run_agent",
                "finalize": "finalize",
            },
        )
        builder.add_conditional_edges(
            "package_candidate",
            self._route_after_package,
            {"evaluate_h200": "evaluate_h200", "wait": END},
        )
        builder.add_edge("evaluate_h200", "ingest_result")
        builder.add_edge("ingest_result", "select_candidate")
        builder.add_conditional_edges(
            "select_candidate",
            self._route_after_selection,
            {"run_agent": "run_agent", "finalize": "finalize"},
        )
        builder.add_edge("finalize", END)
        return builder.compile(checkpointer=self.checkpointer)

    @staticmethod
    def _route_start(state: TrialState) -> str:
        if state.get("status") == "awaiting_h200_result":
            if not state.get("evaluation_result_path"):
                raise ValueError("trial is waiting for --result")
            return "ingest_result"
        if state.get("status") == "finished":
            return "finalize"
        return "run_agent"

    @staticmethod
    def _route_after_selection(state: TrialState) -> str:
        return "finalize" if state.get("termination_reason") else "run_agent"

    @staticmethod
    def _route_after_checks(state: TrialState) -> str:
        if state.get("termination_reason"):
            return "finalize"
        return "package_candidate" if state.get("status") == "packaging" else "run_agent"

    @staticmethod
    def _route_after_package(state: TrialState) -> str:
        study = StudyConfig.model_validate(state["study"])
        target = TrialGraph._target(study, state["language"])
        if target.evaluate_locally or state.get("auto_evaluate"):
            return "evaluate_h200"
        return "wait"

    def _metadata(self, state: TrialState) -> dict[str, Any]:
        return {
            "study_id": state["study"]["study_id"],
            "task_version": state["study"]["task_version"],
            "trial_id": state["trial_id"],
            "model_id": state["resolved_model_id"],
            "language": state["language"],
            "iteration": state["iteration"],
            "baseline_commit": state["baseline_commit"],
            "graph_hash": state["graph_hash"],
        }

    def _record(self, name: str, state: TrialState, event: str, **fields: Any) -> None:
        """Local JSONL is the source of truth; LangSmith traces are best-effort."""
        append_jsonl(
            self.project / "results" / f"{name}.jsonl",
            {
                "event": event,
                "recorded_at": time.time(),
                "study_id": state["study"]["study_id"],
                "trial_id": state["trial_id"],
                "model_alias": state["model_alias"],
                "resolved_model_id": state["resolved_model_id"],
                "language": state["language"],
                "replicate": state["replicate"],
                "iteration": state["iteration"],
                **fields,
            },
        )

    @staticmethod
    def _target(study: StudyConfig, language: str) -> LanguageTarget:
        for target in study.languages:
            if target.id == language:
                return target
        raise ValueError(f"unknown language {language!r}")

    def _run_agent(self, state: TrialState) -> dict[str, Any]:
        study = StudyConfig.model_validate(state["study"])
        target = self._target(study, state["language"])
        worktree = self._worktree(state)
        selector = next(m for m in study.models if m.alias == state["model_alias"])
        if selector.scaffold and not target.workspace_paths:
            # Without a separate workspace the scaffold's files would land in the candidate.
            raise ValueError(f"scaffold {selector.scaffold!r} needs workspace_paths on {target.id}")
        previous_agent = state.get("agent_workspace")
        agent_workspace = self.manager.materialize_agent_workspace(
            worktree,
            target.workspace_paths,
            state["trial_id"],
        )
        try:
            if selector.scaffold == "kda":
                # Before the old workspace goes: KDA's notes carry to the next turn.
                previous = Path(previous_agent) if previous_agent else None
                if previous is not None and previous.resolve() == worktree.project.resolve():
                    previous = None
                prepare_kda_workspace(agent_workspace, previous)
            if previous_agent:
                self.manager.cleanup_agent_workspace(Path(previous_agent), worktree.project)
        except Exception:
            self.manager.cleanup_agent_workspace(agent_workspace, worktree.project)
            raise
        feedback = ""
        if state.get("evaluation"):
            feedback = "\n\nPrevious evaluation:\n" + json.dumps(
                _evaluation_for_agent_feedback(state["evaluation"]),
                sort_keys=True,
                indent=2,
            )
        if state.get("last_feedback"):
            feedback += "\n\nLocal validation feedback:\n" + state["last_feedback"]
        prompt = state["prompt"] + feedback
        if selector.scaffold == "kda":
            prompt = kda_prompt(
                prompt,
                target,
                target.evaluation or study.evaluation,
                task_name=study.task_version,
                first_turn=not state.get("evaluation"),
            )
        runner_options: dict[str, Any] = {}
        if selector.scaffold:
            runner_options["scaffold"] = selector.scaffold
        try:
            with trace_span(
                "coding_agent",
                inputs={"prompt": prompt, "workspace": str(agent_workspace)},
                metadata=self._metadata(state),
                include_content=study.trace_content,
                run_type="llm",
            ) as span:
                agent_started = time.time()
                try:
                    run = self.model_runner(
                        state["resolved_model_id"],
                        agent_workspace,
                        prompt,
                        **runner_options,
                    )
                except Exception as exception:
                    self._record(
                        "agent_runs",
                        state,
                        "agent_run_error",
                        started_at=agent_started,
                        wall_seconds=time.time() - agent_started,
                        error=repr(exception)[-4000:],
                    )
                    raise
                agent_seconds = time.time() - agent_started
                cumulative = _sum_tokens(state.get("token_usage", {}), run.usage)
                charged = (run.cost or {}).get("charged_cents") or 0
                self._record(
                    "agent_runs",
                    state,
                    "agent_run",
                    agent_id=run.agent_id,
                    cursor_run_id=run.run_id,
                    status=run.status,
                    started_at=agent_started,
                    wall_seconds=agent_seconds,
                    token_usage=run.usage.model_dump(),
                    cumulative_token_usage=cumulative.model_dump(),
                    billed_cost=run.cost,
                )
                outputs = {
                    "status": run.status,
                    "response": run.response,
                    "agent_id": run.agent_id,
                    "run_id": run.run_id,
                    "token_usage": run.usage.model_dump(),
                    "cost": run.cost,
                }
                if span is not None:
                    span.add_metadata(
                        {
                            "token_input": run.usage.input_tokens,
                            "token_output": run.usage.output_tokens,
                            "token_cache_read": run.usage.cache_read_tokens,
                            "token_cache_write": run.usage.cache_write_tokens,
                            "token_total": run.usage.total_tokens,
                            "token_reasoning": run.usage.reasoning_tokens,
                            "token_usage_available": run.usage.available,
                        }
                    )
                add_trace_outputs(span, outputs, study.trace_content)
            # A turn that exhausts the tool-turn cap keeps its edits and is scored.
            if run.status not in {"finished", "success", "error_max_turns"}:
                raise RuntimeError(
                    f"Agent run failed with status {run.status}: {run.response}"
                )
            self.manager.sync_editable_from_agent(
                worktree,
                agent_workspace,
                target.editable_paths,
            )
        except Exception:
            self.manager.cleanup_agent_workspace(agent_workspace, worktree.project)
            raise
        return {
            "status": "checking",
            "response": run.response,
            "agent_id": run.agent_id,
            "cursor_run_id": run.run_id,
            "billed_cost": run.cost,
            "token_usage": cumulative.model_dump(),
            "total_tokens": cumulative.total_tokens,
            "agent_workspace": str(agent_workspace),
            "agent_seconds": state.get("agent_seconds", 0.0) + agent_seconds,
            "charged_cents": state.get("charged_cents", 0.0) + charged,
        }

    def _public_checks(self, state: TrialState) -> dict[str, Any]:
        study = StudyConfig.model_validate(state["study"])
        target = self._target(study, state["language"])
        command = public_test_argv(target.public_test_command)
        validation_error = ""
        try:
            self.manager.validate_changes(self._worktree(state), target.editable_paths)
        except ValueError as exception:
            validation_error = str(exception)
        with trace_span(
            "public_checks",
            inputs={"command": command},
            metadata=self._metadata(state),
            include_content=study.trace_content,
            run_type="tool",
        ) as span:
            check_started = time.time()
            completed = subprocess.run(
                command,
                cwd=state["workspace"],
                text=True,
                capture_output=True,
                timeout=min(study.budgets.max_wall_seconds, 1800),
            )
            check_seconds = time.time() - check_started
            result = {
                "command": command,
                "exit_code": completed.returncode or (2 if validation_error else 0),
                "stdout": completed.stdout[-50_000:],
                "stderr": (completed.stderr + "\n" + validation_error).strip()[-50_000:],
            }
            add_trace_outputs(span, result, study.trace_content)
        self._record(
            "agent_runs",
            state,
            "public_check",
            passed=not result["exit_code"],
            exit_code=result["exit_code"],
            wall_seconds=check_seconds,
            stderr_tail=str(result["stderr"])[-2000:],
        )
        public_check_seconds = state.get("public_check_seconds", 0.0) + check_seconds
        if result["exit_code"]:
            next_iteration = state["iteration"] + 1
            reason = self._budget_reason(state, next_iteration, study)
            return {
                "status": "finishing" if reason else "optimizing",
                "public_test": result,
                "iteration": next_iteration,
                "last_feedback": str(result["stderr"])[-4000:],
                "termination_reason": reason,
                "public_check_seconds": public_check_seconds,
            }
        return {
            "status": "packaging",
            "public_test": result,
            "last_feedback": "",
            "public_check_seconds": public_check_seconds,
        }

    def _worktree(self, state: TrialState) -> Worktree:
        return Worktree(
            repository=self.manager.repository,
            root=Path(state["worktree_root"]),
            project=Path(state["workspace"]),
            baseline_commit=state["baseline_commit"],
        )

    def _package_candidate(self, state: TrialState) -> dict[str, Any]:
        study = StudyConfig.model_validate(state["study"])
        target = self._target(study, state["language"])
        with trace_span(
            "package_candidate",
            inputs={"iteration": state["iteration"]},
            metadata=self._metadata(state),
            include_content=study.trace_content,
            run_type="tool",
        ) as span:
            manifest, bundle = self.manager.package(
                self._worktree(state),
                state["trial_id"],
                state["iteration"],
                target.editable_paths,
                state.get("parent_candidate_id"),
                state["language"],
                study.task_version,
                state["study_hash"],
                state["prompt"],
                target.evaluation or study.evaluation,
                target.kernel_family,
            )
            add_trace_outputs(
                span,
                {
                    "candidate_id": manifest.candidate_id,
                    "patch_sha256": manifest.patch_sha256,
                },
                study.trace_content,
            )
        append_jsonl(
            self.project / "results" / "candidate_events.jsonl",
            {
                "event": "candidate_packaged",
                "manifest": manifest.model_dump(mode="json"),
                "agent_id": state["agent_id"],
                "cursor_run_id": state["cursor_run_id"],
                "token_usage": state["token_usage"],
                "billed_cost": state.get("billed_cost"),
            },
        )
        return {
            "status": "awaiting_h200_result",
            "candidate_id": manifest.candidate_id,
            "candidate_bundle": str(bundle),
            "parent_candidate_id": manifest.candidate_id,
            "evaluation_result_path": "",
            "last_feedback": "",
        }

    def _evaluate_h200(self, state: TrialState) -> dict[str, Any]:
        started = time.time()
        try:
            result_path = self._run_evaluation(state)
        except Exception as exception:
            self._record(
                "evaluation_events",
                state,
                "evaluation_error",
                candidate_id=state["candidate_id"],
                wall_seconds=time.time() - started,
                error=repr(exception)[-4000:],
            )
            raise
        wall_seconds = time.time() - started
        return {
            "status": "awaiting_h200_result",
            "evaluation_result_path": str(result_path),
            "evaluation_wall_seconds": wall_seconds,
            "evaluation_seconds": state.get("evaluation_seconds", 0.0) + wall_seconds,
        }

    def _run_evaluation(self, state: TrialState) -> Path:
        study = StudyConfig.model_validate(state["study"])
        target = self._target(study, state["language"])
        if target.evaluate_locally:
            with trace_span(
                "evaluate_local",
                inputs={"candidate_id": state["candidate_id"], "backend": target.backend},
                metadata=self._metadata(state),
                include_content=study.trace_content,
                run_type="tool",
            ) as span:
                result_path = self.local_evaluate_runner(
                    self.project,
                    Path(state["workspace"]),
                    Path(state["candidate_bundle"]),
                )
                add_trace_outputs(
                    span,
                    {"result_path": str(result_path)},
                    study.trace_content,
                )
            return result_path
        if not state.get("orcd"):
            raise ValueError("auto GPU evaluation requires an ORCD config")
        orcd = OrcdConfig.model_validate(state["orcd"])
        disk = self.project / "config" / "orcd.yaml"
        if disk.is_file():
            from .config import load_orcd

            # A continued trial keeps the ORCD config from when it started.
            # The hold id and scratch path are operational and must follow the file.
            current = load_orcd(disk)
            updates = {
                "salloc_job_id": current.salloc_job_id.strip(),
                "scratch_root": current.scratch_root,
                "exclude": current.exclude.strip(),
            }
            orcd = orcd.model_copy(update=updates)
        with trace_span(
            "evaluate_h200",
            inputs={
                "candidate_id": state["candidate_id"],
                "eval": (
                    f"srun --jobid={orcd.salloc_job_id}"
                    if orcd.salloc_job_id.strip()
                    else "sbatch --parsable"
                ),
            },
            metadata=self._metadata(state),
            include_content=study.trace_content,
            run_type="tool",
        ) as span:
            result_path = self.evaluate_runner(
                orcd,
                Path(state["candidate_bundle"]),
                self.project,
            )
            add_trace_outputs(
                span,
                {"result_path": str(result_path)},
                study.trace_content,
            )
        return result_path

    def _ingest_result(self, state: TrialState) -> dict[str, Any]:
        study = StudyConfig.model_validate(state["study"])
        path = Path(state["evaluation_result_path"])
        with trace_span(
            "ingest_h200_result",
            inputs={"result_path": str(path), "candidate_id": state["candidate_id"]},
            metadata=self._metadata(state),
            include_content=study.trace_content,
            run_type="tool",
        ) as span:
            data = _load_result_json(path.read_text(encoding="utf-8"))
            result = EvaluationResult.model_validate(data)
            if result.candidate_id != state["candidate_id"]:
                raise ValueError(
                    f"result candidate {result.candidate_id} does not match {state['candidate_id']}"
                )
            if result.language != state["language"]:
                raise ValueError(
                    f"result language {result.language} does not match {state['language']}"
                )
            if result.status != "error":
                target = self._target(study, state["language"])
                expected = (target.evaluation or study.evaluation).correctness_dtypes
                seen = {case.get("dtype") for case in result.correctness_cases}
                missing = sorted(set(expected) - seen)
                if missing:
                    raise ValueError(
                        f"result has no {', '.join(missing)} correctness cases; "
                        f"{result.evaluator_version} predates the study's evaluator"
                    )
            result_hash = sha256_file(path)
            evaluation = result.model_dump(mode="json")
            evaluation["result_sha256"] = result_hash
            add_trace_outputs(
                span,
                {
                    "correct": result.correct,
                    "speedup": result.geometric_mean_speedup,
                    "result_sha256": result_hash,
                },
                study.trace_content,
            )
        first_correct: dict[str, Any] = {}
        if result.correct and state.get("first_correct_iteration") is None:
            first_correct = {
                "first_correct_iteration": state["iteration"],
                "tokens_to_correctness": int(state.get("total_tokens") or 0),
            }
        self._record(
            "evaluation_events",
            state,
            "evaluation_ingested",
            candidate_id=result.candidate_id,
            correct=result.correct,
            geometric_mean_speedup=result.geometric_mean_speedup,
            wall_seconds=state.get("evaluation_wall_seconds"),
            evaluation=evaluation,
            **first_correct,
        )
        return {
            "status": "selecting",
            "evaluation": evaluation,
            "h200_evaluations": state["h200_evaluations"] + 1,
            "evaluation_result_path": "",
            "evaluation_wall_seconds": None,
            **first_correct,
        }

    def _select_candidate(self, state: TrialState) -> dict[str, Any]:
        study = StudyConfig.model_validate(state["study"])
        target = self._target(study, state["language"])
        evaluation = EvaluationResult.model_validate(state["evaluation"])
        incumbent_speedup = state.get("incumbent_speedup")
        incumbent_candidate = state.get("incumbent_candidate_id")
        no_improvement_streak = int(state.get("no_improvement_streak") or 0)
        improved = False
        if evaluation.correct and evaluation.geometric_mean_speedup is not None:
            reference = incumbent_speedup if incumbent_speedup is not None else 1.0
            evaluation_config = target.evaluation or study.evaluation
            required = reference * (1 + evaluation_config.min_relative_improvement)
            if incumbent_speedup is None:
                if evaluation.geometric_mean_speedup >= 1.0:
                    incumbent_speedup = evaluation.geometric_mean_speedup
                    incumbent_candidate = evaluation.candidate_id
            elif evaluation.geometric_mean_speedup > incumbent_speedup:
                incumbent_speedup = evaluation.geometric_mean_speedup
                incumbent_candidate = evaluation.candidate_id
            improved = evaluation.geometric_mean_speedup >= required
            if improved:
                no_improvement_streak = 0
            else:
                no_improvement_streak += 1
        else:
            no_improvement_streak = 0

        if incumbent_candidate != evaluation.candidate_id:
            self.manager.restore_candidate(
                self._worktree(state),
                target.editable_paths,
                incumbent_candidate,
            )

        next_iteration = state["iteration"] + 1
        reason = self._budget_reason(state, next_iteration, study)
        stop_after = study.budgets.no_improvement_streak_to_stop
        if (
            reason is None
            and evaluation.correct
            and not improved
            and no_improvement_streak >= stop_after
        ):
            reason = "no_significant_improvement"
        selected = {
            "status": "finishing" if reason else "optimizing",
            "iteration": next_iteration,
            "incumbent_candidate_id": incumbent_candidate,
            "incumbent_speedup": incumbent_speedup,
            "no_improvement_streak": no_improvement_streak,
            "termination_reason": reason,
        }
        with trace_span(
            "select_candidate",
            inputs={
                "candidate_id": evaluation.candidate_id,
                "correct": evaluation.correct,
                "speedup": evaluation.geometric_mean_speedup,
            },
            metadata=self._metadata(state),
            include_content=study.trace_content,
        ) as span:
            add_trace_outputs(span, selected, study.trace_content)
        return selected

    @staticmethod
    def _budget_reason(
        state: TrialState,
        next_iteration: int,
        study: StudyConfig,
    ) -> str | None:
        # Queue time for an H200 is not agent work. Counting it stopped improving
        # GPU trials after one scored turn, before the iteration budget.
        elapsed = float(state.get("agent_seconds") or 0) + float(
            state.get("public_check_seconds") or 0
        )
        if next_iteration > study.budgets.max_agent_iterations:
            return "agent_iteration_budget"
        if state["h200_evaluations"] >= study.budgets.max_h200_evaluations:
            return "h200_evaluation_budget"
        if state["total_tokens"] >= study.budgets.max_total_tokens:
            return "token_budget"
        if elapsed >= study.budgets.max_wall_seconds:
            return "wall_time_budget"
        return None

    def _finalize(self, state: TrialState) -> dict[str, Any]:
        token_usage = TokenRecord.model_validate(state.get("token_usage", {}))
        record = TrialRecord(
            study_id=state["study"]["study_id"],
            trial_id=state["trial_id"],
            model_alias=state["model_alias"],
            resolved_model_id=state["resolved_model_id"],
            language=state["language"],
            replicate=state["replicate"],
            status="finished",
            iteration=state["iteration"],
            h200_evaluations=state["h200_evaluations"],
            token_usage=token_usage,
            incumbent_candidate_id=state.get("incumbent_candidate_id"),
            incumbent_speedup=state.get("incumbent_speedup"),
            first_correct_iteration=state.get("first_correct_iteration"),
            tokens_to_correctness=state.get("tokens_to_correctness"),
            termination_reason=state.get("termination_reason") or "already_finished",
            metadata={
                "study_hash": state["study_hash"],
                "graph_hash": state["graph_hash"],
                "baseline_commit": state["baseline_commit"],
                "started_at": state.get("started_at"),
                "finished_at": time.time(),
                "wall_seconds": (
                    time.time() - state["started_at"] if state.get("started_at") else None
                ),
                "agent_seconds": state.get("agent_seconds", 0.0),
                "public_check_seconds": state.get("public_check_seconds", 0.0),
                "evaluation_seconds": state.get("evaluation_seconds", 0.0),
                "charged_cents": state.get("charged_cents", 0.0),
            },
        )
        append_jsonl(self.project / "results" / "trials.jsonl", record)
        if state.get("agent_workspace"):
            self.manager.cleanup_agent_workspace(
                Path(state["agent_workspace"]),
                Path(state["workspace"]),
            )
        self.manager.cleanup_worktree(Path(state["worktree_root"]))
        return {"status": "finished"}

    def start(
        self,
        *,
        study: StudyConfig,
        study_hash: str,
        trial_id: str,
        model_alias: str,
        resolved_model_id: str,
        language: str,
        replicate: int,
        baseline_commit: str = "HEAD",
        orcd: OrcdConfig | None = None,
    ) -> TrialState:
        worktree = self.manager.create_worktree(trial_id, baseline_commit)
        target = self._target(study, language)
        prompt = (worktree.project / target.prompt_path).read_text(encoding="utf-8")
        prompt = (
            prompt.rstrip()
            + "\n\nPublic test command (run it from the workspace root):\n    "
            + shlex.join(public_test_argv(target.public_test_command))
            + "\n"
        )
        initial: TrialState = {
            "study": study.model_dump(mode="json"),
            "study_hash": study_hash,
            "graph_hash": sha256_file(Path(__file__)),
            "trial_id": trial_id,
            "model_alias": model_alias,
            "resolved_model_id": resolved_model_id,
            "language": language,
            "replicate": replicate,
            "seed": study.seed + replicate,
            "started_monotonic": time.monotonic(),
            "started_at": time.time(),
            "agent_seconds": 0.0,
            "public_check_seconds": 0.0,
            "evaluation_seconds": 0.0,
            "evaluation_wall_seconds": None,
            "charged_cents": 0.0,
            "baseline_commit": worktree.baseline_commit,
            "worktree_root": str(worktree.root),
            "workspace": str(worktree.project),
            "status": "new",
            "iteration": 1,
            "h200_evaluations": 0,
            "total_tokens": 0,
            "token_usage": TokenRecord(disjoint=True).model_dump(),
            "prompt": prompt,
            "parent_candidate_id": None,
            "incumbent_candidate_id": None,
            "incumbent_speedup": None,
            "no_improvement_streak": 0,
            "first_correct_iteration": None,
            "tokens_to_correctness": None,
            "termination_reason": None,
            "last_feedback": "",
            "orcd": orcd.model_dump(mode="json") if orcd else None,
            "auto_evaluate": bool(orcd and orcd.auto_evaluate),
        }
        metadata: dict[str, Any] = {
            "study_id": study.study_id,
            "task_version": study.task_version,
            "trial_id": trial_id,
            "model_id": resolved_model_id,
            "language": language,
            "baseline_commit": worktree.baseline_commit,
            "study_hash": study_hash,
        }
        config: dict[str, Any] = {
            "configurable": {"thread_id": trial_id},
            # Node spans are emitted explicitly so trace_content=false cannot
            # leak the full LangGraph state through automatic callbacks.
            "callbacks": [],
            "metadata": metadata,
            "run_name": "kernel_agent_trial",
        }
        with trace_span(
            "kernel_agent_trial",
            inputs={
                "trial_id": trial_id,
                "model_id": resolved_model_id,
                "baseline_commit": worktree.baseline_commit,
            },
            metadata=metadata,
            include_content=study.trace_content,
        ) as span:
            result = cast(TrialState, self.graph.invoke(initial, config=config))
            add_trace_outputs(
                span,
                {"status": result["status"], "candidate_id": result.get("candidate_id")},
                study.trace_content,
            )
            return result

    def resume(self, trial_id: str, result_path: Path) -> TrialState:
        config = {"configurable": {"thread_id": trial_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot.values:
            raise KeyError(f"unknown trial: {trial_id}")
        if snapshot.values.get("status") != "awaiting_h200_result":
            raise ValueError(f"trial is not awaiting a result: {snapshot.values.get('status')}")
        values = cast(TrialState, snapshot.values)
        study = StudyConfig.model_validate(values["study"])
        metadata = self._metadata(values)
        with trace_span(
            "kernel_agent_trial_resume",
            inputs={"trial_id": trial_id, "result_path": str(result_path)},
            metadata=metadata,
            include_content=study.trace_content,
        ) as span:
            result = cast(
                TrialState,
                self.graph.invoke(
                    {"evaluation_result_path": str(result_path.resolve())},
                    config={
                        **config,
                        "callbacks": [],
                        "metadata": metadata,
                        "run_name": "kernel_agent_trial_resume",
                    },
                ),
            )
            add_trace_outputs(
                span,
                {"status": result["status"], "candidate_id": result.get("candidate_id")},
                study.trace_content,
            )
            return result

    def pending_nodes(self, trial_id: str) -> tuple[str, ...]:
        snapshot = self.graph.get_state({"configurable": {"thread_id": trial_id}})
        return tuple(snapshot.next) if snapshot.values else ()

    def continue_trial(self, trial_id: str) -> TrialState:
        """Re-run the node that was interrupted (e.g. an H200 eval), keeping earlier turns."""
        if not self.pending_nodes(trial_id):
            raise ValueError(f"trial {trial_id} has no interrupted step to continue")
        values = self.state(trial_id)
        return cast(
            TrialState,
            self.graph.invoke(
                None,
                config={
                    "configurable": {"thread_id": trial_id},
                    "callbacks": [],
                    "metadata": self._metadata(values),
                    "run_name": "kernel_agent_trial_continue",
                },
            ),
        )

    def state(self, trial_id: str) -> TrialState:
        snapshot = self.graph.get_state({"configurable": {"thread_id": trial_id}})
        if not snapshot.values:
            raise KeyError(f"unknown trial: {trial_id}")
        return cast(TrialState, dict(snapshot.values))


def geometric_mean(values: list[float]) -> float:
    if not values or any(value <= 0 for value in values):
        raise ValueError("geometric mean requires positive values")
    return math.exp(sum(math.log(value) for value in values) / len(values))
