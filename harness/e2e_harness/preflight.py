"""Pre-flight validator for stage outputs before returning control to the engine.

Agents and adversarial Builder/Reviewer loops can invoke `run.py preflight --request <req>`
inside the current attempt so schema, SHA256, skill receipt, task_contracts, and git
cleanliness issues are caught and fixed before burning a controller retry.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from .blocks import frozen_task_ids
from .cell_driver import BENCHMARK_STAGES, CELL_STAGES
from .config import read_json
from .evidence import validate_result
from .extensions import get_optimizer


FROZEN_TASK_FILENAMES = frozenset(
    {
        "eval.py",
        "reference.py",
        "workload.jsonl",
        "definition.json",
        "TASK.md",
        "timings.csv",
        "ADDITIONAL.md",
    }
)


def _git(repo: str, *args: str) -> str:
    return subprocess.check_output(["git", "-C", repo, *args], text=True, timeout=60).strip()


def check_tuning_optimizer_changes(
    repo: str | Path,
    frozen_head: str,
    allowed_paths: tuple[str, ...] | list[str],
) -> list[str]:
    """Validate any commits made to optimizer_workspace during a tuning stage.

    A tuning stage should normally leave optimizer_workspace untouched. If HEAD
    advances, every touched path must lie under ``allowed_paths`` and no
    pre-existing frozen capture task file (``FROZEN_TASK_FILENAMES``) may be
    modified, deleted, typechanged, or renamed.
    """
    cur = _git(str(repo), "rev-parse", "HEAD")
    if cur == frozen_head:
        return []
    raw = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "--name-status", "-z", frozen_head, "HEAD"],
        text=True,
        timeout=60,
    )
    tokens = [t for t in raw.split("\0") if t]
    entries: list[tuple[str, list[str]]] = []
    idx = 0
    while idx < len(tokens):
        status = tokens[idx]
        idx += 1
        code = status[:1]
        if code in ("R", "C"):
            if idx + 1 >= len(tokens):
                break
            entries.append((code, [tokens[idx], tokens[idx + 1]]))
            idx += 2
        else:
            if idx >= len(tokens):
                break
            entries.append((code, [tokens[idx]]))
            idx += 1

    if not entries:
        return [f"empty commit advanced optimizer_workspace HEAD ({frozen_head} -> {cur})"]

    disallowed_paths: list[str] = []
    tampered_frozen: list[str] = []
    for code, paths in entries:
        for path in paths:
            if not any(path.startswith(pref) for pref in allowed_paths):
                disallowed_paths.append(path)
        if code != "A":
            for path in paths:
                if Path(path).name in FROZEN_TASK_FILENAMES:
                    tampered_frozen.append(f"{code}:{path}")

    errors: list[str] = []
    if disallowed_paths:
        errors.append(
            f"paths outside registration_paths {list(allowed_paths)}: "
            f"{sorted(set(disallowed_paths))}"
        )
    if tampered_frozen:
        errors.append(
            f"modified/deleted frozen capture task files: {sorted(set(tampered_frozen))}"
        )
    return errors


def check_stage(
    request_path: str | Path,
    frozen_model_head: str | None = None,
    frozen_opt_head: str | None = None,
) -> list[str]:
    """Return a list of validation errors for the stage attempt described by request_path."""
    errors: list[str] = []
    request = read_json(request_path)
    out_path = Path(request["output_path"])
    if not out_path.is_file():
        return [f"missing result JSON at {out_path}"]

    try:
        result = read_json(out_path)
    except Exception as exc:
        return [f"invalid JSON in {out_path}: {exc}"]

    try:
        validate_result(result, request, out_path.parent)
    except Exception as exc:
        errors.append(f"validate_result failed: {type(exc).__name__}: {exc}")

    stage = request["stage"]
    if stage == "capture":
        caps = request.get("capabilities", {})
        contracts = result.get("task_contracts", {})
        for name, cap in caps.items():
            if cap.get("supported"):
                got = {c.get("task_id") for c in contracts.get(name, [])}
                want = frozen_task_ids(caps, result, name)
                if got != want:
                    errors.append(
                        f"capture task_contracts mismatch for {name}: "
                        f"got {sorted(got)}, expected {sorted(want)}"
                    )

    if not request.get("simulate", False):
        ws = request["workspace"]
        opt_ws = request["optimizer_workspace"]
        for label, repo in (("workspace", ws), ("optimizer_workspace", opt_ws)):
            try:
                dirty = _git(repo, "status", "--porcelain")
                if dirty:
                    errors.append(f"{label} ({repo}) has uncommitted changes:\n{dirty}")
            except Exception as exc:
                errors.append(f"git status check failed on {label} ({repo}): {exc}")

        if stage in ("integrate", "serving_opt", "compose") or (
            stage == "optimize" and not (result.get("stop") is True and result.get("no_changes") is True)
        ):
            try:
                cur_head = _git(ws, "rev-parse", "HEAD")
                cand = result.get("candidate_commit")
                if cand != cur_head:
                    errors.append(
                        f"{stage} candidate_commit={cand!r} != workspace HEAD={cur_head}"
                    )
            except Exception as exc:
                errors.append(f"git HEAD check failed on workspace: {exc}")

        if frozen_model_head and stage in BENCHMARK_STAGES:
            try:
                cur = _git(ws, "rev-parse", "HEAD")
                if cur != frozen_model_head:
                    errors.append(
                        f"{stage} modified frozen workspace HEAD ({frozen_model_head} -> {cur})"
                    )
            except Exception as exc:
                errors.append(f"frozen workspace check failed: {exc}")

        if frozen_opt_head and stage in CELL_STAGES:
            try:
                allowed = get_optimizer(request["config"]["optimizer"]).registration_paths
                violations = check_tuning_optimizer_changes(opt_ws, frozen_opt_head, allowed)
                if violations:
                    cur = _git(opt_ws, "rev-parse", "HEAD")
                    errors.append(
                        f"{stage} modified frozen optimizer_workspace HEAD "
                        f"({frozen_opt_head} -> {cur}): {'; '.join(violations)}"
                    )
            except Exception as exc:
                errors.append(f"frozen optimizer check failed: {exc}")

    return errors
