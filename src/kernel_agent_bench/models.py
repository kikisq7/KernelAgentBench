from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .schemas import ModelSelector, TokenRecord


def _natural_key(value: str) -> tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)
    )


def resolve_model_ids(
    selectors: Iterable[ModelSelector],
    available_ids: Iterable[str],
) -> dict[str, str]:
    ids = list(available_ids)
    resolved: dict[str, str] = {}
    for selector in selectors:
        pattern = re.compile(selector.match, re.IGNORECASE)
        matches = [model_id for model_id in ids if pattern.search(model_id)]
        if not matches:
            raise ValueError(
                f"no Cursor model matches {selector.alias!r} / {selector.match!r}; "
                f"available: {', '.join(sorted(ids))}"
            )
        resolved[selector.alias] = sorted(matches, key=_natural_key, reverse=True)[0]
    if len(set(resolved.values())) != len(resolved):
        raise ValueError(f"model selectors resolved to duplicate IDs: {resolved}")
    return resolved


def resolve_configured_models(
    selectors: Iterable[ModelSelector],
    available_ids: Iterable[str],
) -> dict[str, str]:
    """Resolve Cursor aliases from a catalog. Direct API aliases use their literal model id."""
    selected = list(selectors)
    resolved = {
        selector.alias: selector.model_id
        for selector in selected
        if selector.provider in {"anthropic", "openai"}
    }
    cursor_selectors = [selector for selector in selected if selector.provider == "cursor"]
    if cursor_selectors:
        resolved.update(resolve_model_ids(cursor_selectors, available_ids))
    if len(resolved) != len(selected):
        raise ValueError(f"model selectors were not all resolved: {resolved}")
    # One model may appear twice when a scaffold sets the arms apart (opus vs kda-opus).
    arms = {(resolved[selector.alias], selector.scaffold) for selector in selected}
    if len(arms) != len(resolved):
        raise ValueError(f"model selectors resolved to duplicate IDs: {resolved}")
    return resolved


def discover_models(selectors: Iterable[ModelSelector]) -> dict[str, str]:
    selected = list(selectors)
    available: list[str] = []
    if any(selector.provider == "cursor" for selector in selected):
        from cursor_sdk import Cursor

        available = [entry.id for entry in Cursor.models.list()]
    return resolve_configured_models(selected, available)


def uses_anthropic(model_id: str) -> bool:
    return model_id.startswith("claude-")


def uses_openai(model_id: str) -> bool:
    return model_id.startswith("gpt-")


@dataclass(frozen=True)
class AgentRun:
    status: str
    agent_id: str
    run_id: str
    response: str
    usage: TokenRecord
    cost: dict[str, Any] | None


def _token_record(usage: Any | None) -> TokenRecord:
    """Cursor's input_tokens already includes cache reads; store the uncached part."""
    if usage is None:
        return TokenRecord(available=False, disjoint=True)
    fresh = max(usage.input_tokens - usage.cache_read_tokens, 0)
    return TokenRecord(
        input_tokens=fresh,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        total_tokens=fresh
        + usage.output_tokens
        + usage.cache_read_tokens
        + usage.cache_write_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        disjoint=True,
    )


def disjoint_token_usage(usage: dict[str, Any], resolved_model_id: str) -> dict[str, Any]:
    """Apply the Cursor correction to a ledger row written before `disjoint` existed."""
    if usage.get("disjoint") or uses_anthropic(resolved_model_id) or uses_openai(
        resolved_model_id
    ):
        return {**usage, "disjoint": True}
    cache_read = int(usage.get("cache_read_tokens") or 0)
    fresh = max(int(usage.get("input_tokens") or 0) - cache_read, 0)
    output = int(usage.get("output_tokens") or 0)
    cache_write = int(usage.get("cache_write_tokens") or 0)
    return {
        **usage,
        "input_tokens": fresh,
        "total_tokens": fresh + output + cache_read + cache_write,
        "disjoint": True,
    }


def _int_field(payload: dict[str, Any], *names: str) -> int:
    for name in names:
        value = payload.get(name)
        if value is not None:
            return int(value)
    return 0


def anthropic_token_record(
    usage: dict[str, Any] | None,
    model_usage: dict[str, Any] | None,
) -> TokenRecord:
    """Prefer per-model totals so subagent and thinking tokens are included."""
    if model_usage:
        rows = [row for row in model_usage.values() if isinstance(row, dict)]
        input_tokens = sum(_int_field(row, "inputTokens", "input_tokens") for row in rows)
        output_tokens = sum(_int_field(row, "outputTokens", "output_tokens") for row in rows)
        cache_read = sum(
            _int_field(row, "cacheReadInputTokens", "cache_read_input_tokens") for row in rows
        )
        cache_write = sum(
            _int_field(row, "cacheCreationInputTokens", "cache_creation_input_tokens")
            for row in rows
        )
        reasoning = sum(_int_field(row, "thinkingTokens", "thinking_tokens") for row in rows)
        return TokenRecord(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            total_tokens=input_tokens + output_tokens + cache_read + cache_write,
            reasoning_tokens=reasoning,
            disjoint=True,
        )
    if not usage:
        return TokenRecord(available=False)
    input_tokens = _int_field(usage, "input_tokens")
    output_tokens = _int_field(usage, "output_tokens")
    cache_read = _int_field(usage, "cache_read_input_tokens")
    cache_write = _int_field(usage, "cache_creation_input_tokens")
    return TokenRecord(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        total_tokens=input_tokens + output_tokens + cache_read + cache_write,
        reasoning_tokens=None,
        disjoint=True,
    )


AnthropicAuthMode = Literal["api", "account"]
_API_CREDENTIALS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
_subscription_login_ok = False


def anthropic_auth_mode() -> AnthropicAuthMode:
    """API key by default when one is set. `KAB_ANTHROPIC_AUTH=account` uses the Claude login."""
    requested = (os.environ.get("KAB_ANTHROPIC_AUTH") or "").strip().lower()
    if requested in {"account", "subscription", "login"}:
        return "account"
    if requested in {"api", "key"}:
        return "api"
    if requested:
        raise RuntimeError(f"KAB_ANTHROPIC_AUTH must be 'api' or 'account', not {requested!r}.")
    if (os.environ.get("ANTHROPIC_API_KEY") or "").strip():
        return "api"
    return "account"


def account_login_error(status: dict[str, Any] | None, *, oauth_token: str = "") -> str | None:
    """None when a Claude subscription login or setup-token is available."""
    if oauth_token.strip():
        return None
    if isinstance(status, dict) and status.get("loggedIn") is True:
        if status.get("authMethod") == "claude.ai" or status.get("storedClaudeAiLogin") is True:
            return None
        return (
            "Claude is logged in without a Pro or Team subscription. "
            "Run `claude`, then `/login` with that account."
        )
    return (
        "No Claude account login. Run `claude`, then `/login`, "
        "or set CLAUDE_CODE_OAUTH_TOKEN from `claude setup-token`."
    )


def claude_subscription_login_error() -> str | None:
    token = (os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or "").strip()
    if token:
        return None
    # An API key in the environment makes `claude auth status` report api_key
    # even when a subscription login is stored.
    with hide_api_credentials():
        try:
            completed = subprocess.run(
                ["claude", "auth", "status"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except FileNotFoundError:
            return "Claude CLI was not found. Install Claude Code and run `claude`, then `/login`."
        except subprocess.TimeoutExpired:
            return "`claude auth status` timed out. Run `claude`, then `/login`."
    raw = completed.stdout.strip()
    payload: dict[str, Any] | None = None
    if raw:
        import json

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            payload = parsed
    if payload is None:
        detail = (completed.stderr or raw or "no status").strip().splitlines()[-1][:300]
        message = account_login_error(None) or "No Claude account login."
        return f"{message} ({detail})"
    return account_login_error(payload)


def require_anthropic_auth() -> AnthropicAuthMode:
    """Fail before a trial starts when the selected Claude credential is missing."""
    global _subscription_login_ok
    mode = anthropic_auth_mode()
    if mode == "api":
        if not (os.environ.get("ANTHROPIC_API_KEY") or "").strip():
            raise RuntimeError(
                "ANTHROPIC_API_KEY is missing. Add it to KernelAgentBench/.env "
                "(see .env.example), or set KAB_ANTHROPIC_AUTH=account to use a Claude login."
            )
        return mode
    if _subscription_login_ok:
        return mode
    error = claude_subscription_login_error()
    if error:
        raise RuntimeError(error)
    _subscription_login_ok = True
    return mode


def anthropic_child_env(
    model_id: str,
    mode: AnthropicAuthMode,
    api_key: str,
    config_dir: str | None,
) -> dict[str, str]:
    """Env passed to the Claude CLI. Account mode must not set an API key or a blank config."""
    env = {"ANTHROPIC_MODEL": model_id}
    if mode == "api":
        env["ANTHROPIC_API_KEY"] = api_key
        if config_dir is not None:
            env["CLAUDE_CONFIG_DIR"] = config_dir
    return env


@contextmanager
def hide_api_credentials() -> Iterator[None]:
    """Drop API credentials so the Claude CLI inherits the subscription login instead."""
    saved = {name: os.environ.pop(name) for name in _API_CREDENTIALS if name in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def run_anthropic_agent(
    model_id: str,
    workspace: Path,
    prompt: str,
    *,
    effort: str = "high",
    scaffold: str = "",
) -> AgentRun:
    """Run one coding-agent turn with the Claude Agent SDK, not Cursor."""
    import asyncio

    mode = require_anthropic_auth()
    api_key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    selected_effort = (os.environ.get("KAB_ANTHROPIC_EFFORT") or effort).strip()
    return asyncio.run(
        _anthropic_query(
            model_id,
            workspace,
            prompt,
            api_key=api_key,
            effort=selected_effort,
            auth_mode=mode,
            scaffold=scaffold,
        )
    )


async def _anthropic_query(
    model_id: str,
    workspace: Path,
    prompt: str,
    *,
    api_key: str,
    effort: str,
    auth_mode: AnthropicAuthMode,
    scaffold: str = "",
) -> AgentRun:
    from claude_agent_sdk import ClaudeAgentOptions, ResultError, ResultMessage, query

    from .scaffolds import KDA_SKILLS

    stderr_lines: list[str] = []

    def _stderr(line: str) -> None:
        stderr_lines.append(line.rstrip())
        del stderr_lines[:-40]

    # API-key runs use an empty config dir so a local Claude login cannot replace the key.
    # Account runs keep the real config dir, where the Pro/Team login is stored.
    config_dir = tempfile.mkdtemp(prefix="kab-claude-") if auth_mode == "api" else None
    try:
        options = ClaudeAgentOptions(
            model=model_id,
            cwd=str(workspace),
            effort=effort,  # type: ignore[arg-type]
            # One unattended edit-and-test turn inside the temp workspace.
            permission_mode="bypassPermissions",
            max_turns=40,
            # `tools` is the whole tool set: a scaffold's skills need the Skill tool in it.
            tools=[
                "Read", "Edit", "Write", "Bash", "Glob", "Grep",
                *(["Skill"] if scaffold else []),
            ],
            disallowed_tools=["WebSearch", "WebFetch", "Task", "Agent"],
            # A scaffold loads only the workspace's .claude/skills (project settings);
            # plain arms load no filesystem settings at all.
            setting_sources=["project"] if scaffold else [],
            # None keeps plain arms exactly as configured in earlier trials.
            skills=list(KDA_SKILLS) if scaffold == "kda" else None,
            strict_mcp_config=True,
            fallback_model=None,
            env=anthropic_child_env(model_id, auth_mode, api_key, config_dir),
            stderr=_stderr,
        )
        result: Any = None
        try:
            with hide_api_credentials() if auth_mode == "account" else nullcontext():
                async for message in query(prompt=prompt, options=options):
                    if isinstance(message, ResultMessage):
                        result = message
        except ResultError as error:
            # The CLI yields the result (with usage) and then exits non-zero.
            # Hitting max_turns ends the turn; other errors still fail it.
            if result is None or error.subtype != "error_max_turns":
                raise
    finally:
        if config_dir is not None:
            shutil.rmtree(config_dir, ignore_errors=True)
    if result is None:
        tail = "\n".join(stderr_lines[-10:])
        raise RuntimeError(f"Anthropic agent returned no result. {tail}".strip())
    tokens = anthropic_token_record(result.usage, result.model_usage)
    cents = None
    if result.total_cost_usd is not None:
        cents = int(round(float(result.total_cost_usd) * 100))
    succeeded = result.subtype == "success" and not result.is_error
    detail = result.result or ""
    if result.errors:
        detail = (detail + "\n" + "\n".join(result.errors)).strip()
    if not succeeded and stderr_lines:
        detail = (detail + "\n" + "\n".join(stderr_lines[-10:])).strip()
    return AgentRun(
        status="finished" if succeeded else str(result.subtype),
        agent_id=str(result.session_id),
        run_id=str(result.uuid or result.session_id),
        response=detail,
        usage=tokens,
        cost={
            "provider": "anthropic",
            "auth": auth_mode,
            "model_id": model_id,
            "effort": effort,
            "scaffold": scaffold or None,
            "total_tokens": tokens.total_tokens,
            "raw_cost_cents": cents,
            "charged_cents": cents,
            "total_cost_usd": result.total_cost_usd,
        },
    )


def openai_token_record(usage: dict[str, Any] | None) -> TokenRecord:
    """OpenAI input_tokens includes cached input; output_tokens includes reasoning."""
    if not usage:
        return TokenRecord(available=False)
    input_tokens = _int_field(usage, "input_tokens")
    cached = _int_field(usage, "cached_input_tokens")
    output_tokens = _int_field(usage, "output_tokens")
    return TokenRecord(
        input_tokens=input_tokens - cached,
        output_tokens=output_tokens,
        cache_read_tokens=cached,
        cache_write_tokens=0,
        total_tokens=input_tokens + output_tokens,
        reasoning_tokens=_int_field(usage, "reasoning_output_tokens"),
        disjoint=True,
    )


@dataclass
class CodexTurn:
    thread_id: str = ""
    response: str = ""
    usage: dict[str, int] | None = None
    failure: str = ""
    errors: list[str] | None = None


def parse_codex_events(lines: Iterable[str]) -> CodexTurn:
    """Fold `codex exec --json` JSONL into one turn. Usage is summed over turns."""
    import json

    turn = CodexTurn(errors=[])
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = event.get("type")
        if kind == "thread.started":
            turn.thread_id = str(event.get("thread_id") or "")
        elif kind == "item.completed":
            item = event.get("item") or {}
            if item.get("type") == "agent_message":
                turn.response = str(item.get("text") or "")
        elif kind == "turn.completed":
            usage = event.get("usage") or {}
            totals = dict(turn.usage or {})
            for name, value in usage.items():
                if isinstance(value, int):
                    totals[name] = totals.get(name, 0) + value
            turn.usage = totals
        elif kind == "turn.failed":
            turn.failure = str((event.get("error") or {}).get("message") or "turn failed")
        elif kind == "error":
            turn.errors = [*(turn.errors or []), str(event.get("message") or "")][-10:]
    return turn


def codex_binary() -> str:
    override = (os.environ.get("KAB_CODEX_BIN") or "").strip()
    if override:
        return override
    local = (
        Path(__file__).resolve().parents[2]
        / ".kernel-agent-bench/tools/node_modules/.bin/codex"
    )
    if local.is_file():
        return str(local)
    found = shutil.which("codex")
    if not found:
        raise RuntimeError(
            "Codex CLI not found. Install it with "
            "`npm install --prefix .kernel-agent-bench/tools @openai/codex@0.167.0` "
            "or set KAB_CODEX_BIN."
        )
    return found


def run_openai_agent(
    model_id: str,
    workspace: Path,
    prompt: str,
    *,
    effort: str = "high",
) -> AgentRun:
    """Run one coding-agent turn against the OpenAI API via the Codex CLI, not Cursor."""
    import subprocess

    api_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to KernelAgentBench/.env "
            "(see .env.example). GPT trials do not use CURSOR_API_KEY."
        )
    selected_effort = (os.environ.get("KAB_OPENAI_EFFORT") or effort).strip()
    binary = codex_binary()
    version = subprocess.run(
        [binary, "--version"], text=True, capture_output=True, check=False
    ).stdout.strip()
    command = [
        binary,
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        # One unattended edit-and-test turn inside the temp workspace. The Julia
        # tests write to ~/.julia, which the Codex sandbox would block.
        "--dangerously-bypass-approvals-and-sandbox",
        "--cd",
        str(workspace),
        "--model",
        model_id,
        "-c",
        f'model_reasoning_effort="{selected_effort}"',
        "-c",
        'web_search="disabled"',
        "--disable",
        "multi_agent",
        "--disable",
        "plugins",
        "--disable",
        "apps",
        "-",
    ]
    # Empty CODEX_HOME so a local ChatGPT login cannot replace the API key.
    codex_home = tempfile.mkdtemp(prefix="kab-codex-")
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"OPENAI_API_KEY", "CODEX_API_KEY", "CURSOR_API_KEY", "ANTHROPIC_API_KEY"}
    }
    env.update({"CODEX_API_KEY": api_key, "CODEX_HOME": codex_home})
    try:
        completed = subprocess.run(
            command,
            input=prompt,
            text=True,
            capture_output=True,
            env=env,
            check=False,
        )
    finally:
        shutil.rmtree(codex_home, ignore_errors=True)
    turn = parse_codex_events(completed.stdout.splitlines())
    stderr_tail = "\n".join(completed.stderr.splitlines()[-10:])
    if turn.usage is None:
        detail = "\n".join([turn.failure, *(turn.errors or [])[-3:], stderr_tail]).strip()
        raise RuntimeError(
            f"OpenAI agent returned no completed turn (exit {completed.returncode}). {detail}"
        )
    tokens = openai_token_record(turn.usage)
    succeeded = completed.returncode == 0 and not turn.failure
    detail = turn.response
    if not succeeded:
        detail = "\n".join([detail, turn.failure, stderr_tail]).strip()
    return AgentRun(
        status="finished" if succeeded else "failed",
        agent_id=turn.thread_id,
        run_id=turn.thread_id,
        response=detail,
        usage=tokens,
        cost={
            "provider": "openai",
            "model_id": model_id,
            "effort": selected_effort,
            "codex_version": version,
            "total_tokens": tokens.total_tokens,
            # Codex does not report a price; derive it from tokens offline.
            "raw_cost_cents": None,
            "charged_cents": None,
        },
    )


def run_coding_agent(
    model_id: str, workspace: Path, prompt: str, *, scaffold: str = ""
) -> AgentRun:
    if uses_anthropic(model_id):
        return run_anthropic_agent(model_id, workspace, prompt, scaffold=scaffold)
    if scaffold:
        raise ValueError(f"scaffold {scaffold!r} runs on Claude only, not {model_id}")
    if uses_openai(model_id):
        return run_openai_agent(model_id, workspace, prompt)
    return run_cursor_agent(model_id, workspace, prompt)


def run_cursor_agent(model_id: str, workspace: Path, prompt: str) -> AgentRun:
    from cursor_sdk import Agent, LocalAgentOptions

    api_key = (os.environ.get("CURSOR_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(
            "CURSOR_API_KEY is missing. Add it to KernelAgentBench/.env "
            "(see .env.example) or export it in your shell."
        )

    with Agent.create(
        model=model_id,
        api_key=api_key,
        local=LocalAgentOptions(cwd=str(workspace)),
    ) as agent:
        run = agent.send(prompt)
        status_notes: list[str] = []
        for message in run.messages():
            if getattr(message, "type", "") != "status":
                continue
            note = str(getattr(message, "message", "") or "").strip()
            if note and note.upper() != "RUNNING":
                status_notes.append(note)
        result = run.wait()
        response = result.result or ""
        if not response and status_notes:
            response = "\n".join(status_notes)
        cost: dict[str, Any] | None = None
        try:
            billed = agent.get_usage()
            cost = {
                "total_tokens": billed.usage.total_tokens,
                "raw_cost_cents": billed.cost.raw_cost_cents if billed.cost else None,
                "charged_cents": billed.cost.charged_cents if billed.cost else None,
            }
        except Exception:
            # Per-run billed usage may lag or be unavailable for an account.
            cost = None
        return AgentRun(
            status=str(result.status),
            agent_id=agent.agent_id,
            run_id=run.id,
            response=response,
            usage=_token_record(result.usage),
            cost=cost,
        )
