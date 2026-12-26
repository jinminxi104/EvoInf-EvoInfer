"""Tests for tuning snapshot protection:
1. Proper text decoding + frozen capture task file immutability in tuning optimizer diff checks.
2. Dedicated SNAPSHOT_TUNING prompt for CELL_STAGES (block/layer/route).
3. Physical read-only (chmod a-w) lock on optimizer_workspace during direct/generic tuning stages.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness import agent, config, evidence, mock, preflight  # noqa: E402
from e2e_harness.engine import Controller, readonly_tree  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _git_commit_all(repo: Path, message: str, allow_empty: bool = False) -> str:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    cmd = [
        "git",
        "-C",
        str(repo),
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@localhost",
        "commit",
        "-qm",
        message,
    ]
    if allow_empty:
        cmd.append("--allow-empty")
    subprocess.run(cmd, check=True)
    return _git(repo, "rev-parse", "HEAD")


def _init_optimizer_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    (repo / "src").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "judge.py").write_text("STRICT = True\n")
    op_dir = repo / "ops" / "E2E" / "op_kda"
    op_dir.mkdir(parents=True, exist_ok=True)
    (op_dir / "eval.py").write_text("# frozen evaluator\n")
    (op_dir / "reference.py").write_text("# frozen reference\n")
    (op_dir / "workload.jsonl").write_text('{"id": "w1"}\n')
    (op_dir / "definition.json").write_text('{"name": "op_kda"}\n')
    (op_dir / "TASK.md").write_text("# Task\n")
    (op_dir / "timings.csv").write_text("w1,1.0\n")
    (op_dir / "ADDITIONAL.md").write_text("# Additional\n")
    return _git_commit_all(repo, "freeze capture task")


def _init_model_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    (repo / "model.py").write_text("VERSION = 1\n")
    return _git_commit_all(repo, "init model")


class TuningOptimizerDiffGuardTests(unittest.TestCase):
    def test_unchanged_head_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "opt"
            frozen = _init_optimizer_repo(repo)
            self.assertEqual(
                preflight.check_tuning_optimizer_changes(repo, frozen, ("ops/",)),
                [],
            )

    def test_added_file_inside_registration_paths_passes_without_bytes_bug(self):
        """Regression test: git diff previously returned bytes so str(b'ops/...') never matched 'ops/'."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "opt"
            frozen = _init_optimizer_repo(repo)
            sol = repo / "ops" / "E2E" / "solutions" / "op_kda"
            sol.mkdir(parents=True, exist_ok=True)
            (sol / "kernel.py").write_text("# candidate\n")
            (sol / "solution.json").write_text('{"ok": true}\n')
            _git_commit_all(repo, "add solution under ops/")
            self.assertEqual(
                preflight.check_tuning_optimizer_changes(repo, frozen, ("ops/",)),
                [],
            )

    def test_path_outside_registration_paths_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "opt"
            frozen = _init_optimizer_repo(repo)
            sub = repo / "submissions" / "op_kda"
            sub.mkdir(parents=True, exist_ok=True)
            (sub / "kernel.py").write_text("# stray\n")
            _git_commit_all(repo, "commit outside registration_paths")
            errs = preflight.check_tuning_optimizer_changes(repo, frozen, ("ops/",))
            self.assertTrue(errs)
            self.assertTrue(any("outside registration_paths" in e for e in errs))
            self.assertTrue(any("submissions/op_kda/kernel.py" in e for e in errs))

    def test_modifying_or_deleting_frozen_capture_files_inside_ops_rejected(self):
        for fname in sorted(preflight.FROZEN_TASK_FILENAMES):
            with self.subTest(action="modify", file=fname):
                with tempfile.TemporaryDirectory() as tmp:
                    repo = Path(tmp) / "opt"
                    frozen = _init_optimizer_repo(repo)
                    target = repo / "ops" / "E2E" / "op_kda" / fname
                    target.write_text("# tampered\n")
                    _git_commit_all(repo, f"tamper {fname}")
                    errs = preflight.check_tuning_optimizer_changes(repo, frozen, ("ops/",))
                    self.assertTrue(
                        any("frozen capture task files" in e and fname in e for e in errs),
                        f"expected frozen task violation for {fname}, got {errs}",
                    )
            with self.subTest(action="delete", file=fname):
                with tempfile.TemporaryDirectory() as tmp:
                    repo = Path(tmp) / "opt"
                    frozen = _init_optimizer_repo(repo)
                    target = repo / "ops" / "E2E" / "op_kda" / fname
                    target.unlink()
                    _git_commit_all(repo, f"delete {fname}")
                    errs = preflight.check_tuning_optimizer_changes(repo, frozen, ("ops/",))
                    self.assertTrue(
                        any("frozen capture task files" in e and fname in e for e in errs),
                        f"expected frozen task deletion violation for {fname}, got {errs}",
                    )

    def test_renaming_frozen_capture_file_inside_ops_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "opt"
            frozen = _init_optimizer_repo(repo)
            src = repo / "ops" / "E2E" / "op_kda" / "eval.py"
            dst = repo / "ops" / "E2E" / "op_kda" / "eval_backup.py"
            src.rename(dst)
            _git_commit_all(repo, "rename frozen eval.py")
            errs = preflight.check_tuning_optimizer_changes(repo, frozen, ("ops/",))
            self.assertTrue(
                any("frozen capture task files" in e and "eval.py" in e for e in errs),
                f"expected frozen task rename violation, got {errs}",
            )

    def test_empty_commit_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "opt"
            frozen = _init_optimizer_repo(repo)
            _git_commit_all(repo, "empty commit", allow_empty=True)
            errs = preflight.check_tuning_optimizer_changes(repo, frozen, ("ops/",))
            self.assertTrue(any("empty commit" in e for e in errs))


class SnapshotTuningPromptTests(unittest.TestCase):
    def test_tuning_stages_use_snapshot_tuning_prompt(self):
        cfg = json.loads((ROOT / "examples" / "campaign.example.json").read_text())
        cfg["cell"]["preflight"]["task_sections"] = ["Objective"]
        for stage in ("block", "layer", "route"):
            parallel = dict(cfg["parallel"][0])
            req = {
                "stage": stage,
                "job_id": f"tp4.r1.{stage}",
                "request_path": "/tmp/r.json",
                "simulate": False,
                "cleanup_manifest": "/tmp/c.json",
                "hardware_instructions": "NVIDIA.",
                "optimizer_instructions": "opt.",
                "optimizer_result_contract": "contract.",
                "config": cfg,
                "parallel": parallel,
            }
            if stage == "route":
                parallel["routes"] = [{"id": "r0", "instructions": "Tune route r0."}]
                req["route_id"] = "r0"
            text = agent.prompt_for(req)
            self.assertIn("PRIVATE read-only snapshots", text)
            self.assertIn("do NOT edit, write files into, or `git commit`", text)
            self.assertIn("`work/`, `exports/`, `evidence/`", text)
            self.assertNotIn("Commit everything you write inside either snapshot", text)


class ReadonlyTreeAndControllerTests(unittest.TestCase):
    def test_readonly_tree_locks_and_restores_even_on_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "opt"
            frozen = _init_optimizer_repo(root)
            script = root / "ops" / "E2E" / "op_kda" / "run.sh"
            script.write_text("#!/bin/sh\necho ok\n")
            script.chmod(0o755)
            ext_target = Path(tmp) / "external.txt"
            ext_target.write_text("external\n")
            link = root / "ops" / "ext_link"
            link.symlink_to(ext_target)

            eval_py = root / "ops" / "E2E" / "op_kda" / "eval.py"
            orig_eval_mode = stat.S_IMODE(eval_py.stat().st_mode)
            orig_script_mode = stat.S_IMODE(script.stat().st_mode)
            orig_dir_mode = stat.S_IMODE(eval_py.parent.stat().st_mode)
            orig_ext_mode = stat.S_IMODE(ext_target.stat().st_mode)

            with self.assertRaises(RuntimeError):
                with readonly_tree(root):
                    # Write bits stripped on files and dirs; execute bits preserved; symlink target untouched.
                    self.assertEqual(stat.S_IMODE(eval_py.stat().st_mode) & 0o222, 0)
                    self.assertEqual(stat.S_IMODE(eval_py.parent.stat().st_mode) & 0o222, 0)
                    self.assertEqual(stat.S_IMODE(script.stat().st_mode) & 0o111, 0o111)
                    self.assertEqual(stat.S_IMODE(ext_target.stat().st_mode), orig_ext_mode)
                    # Read-only git queries keep working while locked.
                    self.assertEqual(_git(root, "rev-parse", "HEAD"), frozen)
                    self.assertEqual(_git(root, "status", "--porcelain"), "?? ops/E2E/op_kda/run.sh\n?? ops/ext_link")
                    if os.geteuid() != 0:
                        with self.assertRaises(PermissionError):
                            eval_py.write_text("mutated\n")
                        with self.assertRaises(PermissionError):
                            (eval_py.parent / "new.py").write_text("new\n")
                    raise RuntimeError("boom")

            # Exact original permissions restored after exception.
            self.assertEqual(stat.S_IMODE(eval_py.stat().st_mode), orig_eval_mode)
            self.assertEqual(stat.S_IMODE(script.stat().st_mode), orig_script_mode)
            self.assertEqual(stat.S_IMODE(eval_py.parent.stat().st_mode), orig_dir_mode)
            eval_py.write_text("# writable again\n")

    def _run_block_controller_case(self, mutate_fn, use_driver: bool = False):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            model_repo = td / "model_repo"
            opt_repo = td / "opt_repo"
            _init_model_repo(model_repo)
            _init_optimizer_repo(opt_repo)

            cfg = mock.demo_config()
            cfg["model"]["repo"] = str(model_repo)
            cfg["model"]["weights"] = str(model_repo)
            cfg["optimizer"] = {
                "kind": "generic",
                "repo": str(opt_repo),
                "platforms": ["nvidia"],
                "registration_paths": ["ops/"],
            }
            cfg["budget"]["wall_seconds"] = 86400
            cfg["budget"]["attempts"] = 1
            cfg["budget"]["rounds"] = 1
            cfg.setdefault("gpu_pool", {})["reservation_dir"] = str(td / "reservations")
            cfg["gpu_pool"]["lock_dirs"] = []
            cfg.setdefault("gates", {})["contract_mode"] = "flexible"
            if use_driver:
                device_doc = td / "DEVICE.md"
                device_doc.write_text("# Device\n## Environment\n## GPU\n## Profiling\n")
                cfg["cell"] = {
                    "device_doc": str(device_doc),
                    "driver": {
                        "launch": ["echo", "{task}"],
                        "hours": {"block": 1.0, "layer": 1.0},
                        "result": {"kind": "command", "argv": ["echo", "ok"]},
                    },
                }
            else:
                cfg.get("cell", {}).pop("driver", None)
            cfg_path = td / "campaign.json"
            config.write_json(cfg_path, cfg)
            loaded = config.load_config(cfg_path)

            observed = {}

            class ProbeBackend:
                def execute(self, request, stop, fds):
                    stage = request["stage"]
                    opt_ws = Path(request["optimizer_workspace"])
                    if stage == "block":
                        eval_py = opt_ws / "ops" / "E2E" / "op_kda" / "eval.py"
                        observed["eval_mode_during_block"] = stat.S_IMODE(eval_py.stat().st_mode)
                        observed["dir_mode_during_block"] = stat.S_IMODE(eval_py.parent.stat().st_mode)
                        if mutate_fn is not None:
                            mutate_fn(opt_ws, observed)
                    mock.MockBackend().execute(request, stop, fds)
                    out_path = Path(request["output_path"])
                    res = config.read_json(out_path)
                    res["simulated"] = False
                    config.write_json(out_path, res)

            layout_name = loaded["parallel"][0]["name"]
            run_dir = td / "run"
            ctrl = Controller(loaded, run_dir, simulate=False, backend=ProbeBackend())
            ctrl.initialize()
            try:
                # Seed discover/baseline/capture passed rows directly so we can execute one block job.
                cap_dir = run_dir / "jobs" / f"{layout_name}.r0.capture" / "attempt-1"
                cap_dir.mkdir(parents=True, exist_ok=True)
                cap_opt = cap_dir / "optimizer"
                subprocess.run(["git", "clone", "--quiet", str(opt_repo), str(cap_opt)], check=True)
                cap_res = {
                    "task_contracts": {
                        "block:kda": [
                            {
                                "task_id": "op_kda",
                                "benchmarks_sha": "a" * 64,
                                "workload_ids": ["w1"],
                                "precision_contract": {"rtol": 1e-2, "atol": 1e-2},
                            }
                        ]
                    }
                }
                cap_res_path = cap_dir / "result.json"
                config.write_json(cap_res_path, cap_res)

                disc_dir = run_dir / "jobs" / f"{layout_name}.r0.discover" / "attempt-1"
                disc_dir.mkdir(parents=True, exist_ok=True)
                disc_res_path = disc_dir / "result.json"
                config.write_json(
                    disc_res_path,
                    {
                        "deployment_contract": {"model": "demo"},
                        "capabilities": {
                            "block:kda": {"supported": True, "task_ids": ["op_kda"], "gpus": 1},
                        },
                    },
                )

                ctrl.db.set(
                    f"{layout_name}.r0.discover",
                    "passed",
                    {
                        "attempts": 1,
                        "result_path": str(disc_res_path),
                        "workspace": str(run_dir / "snapshots" / "model"),
                        "optimizer_workspace": str(run_dir / "snapshots" / "optimizer"),
                    },
                )
                ctrl.db.set(
                    f"{layout_name}.r0.capture",
                    "passed",
                    {
                        "attempts": 1,
                        "result_path": str(cap_res_path),
                        "workspace": str(run_dir / "snapshots" / "model"),
                        "optimizer_workspace": str(cap_opt),
                    },
                )
                ctrl.caps[layout_name] = {"block:kda": {"supported": True, "task_ids": ["op_kda"], "gpus": 1}}

                block_job = {
                    "id": f"{layout_name}.r1.block.kda",
                    "layout": layout_name,
                    "round": 1,
                    "stage": "block",
                    "block_id": "kda",
                    "contract_key": "block:kda",
                    "hard": [f"{layout_name}.r0.capture"],
                    "soft": [],
                    "gpus": 1,
                }
                ctrl.db.set(block_job["id"], "pending", {"attempts": 0})
                state, info = ctrl.execute(block_job, ctrl.db.rows())
                eval_after = (
                    run_dir / "jobs" / f"{layout_name}.r1.block.kda" / "attempt-1" / "optimizer"
                    / "ops" / "E2E" / "op_kda" / "eval.py"
                )
                observed["eval_mode_after_block"] = stat.S_IMODE(eval_after.stat().st_mode)
                return state, info, observed
            finally:
                if ctrl.db is not None:
                    ctrl.db.close()

    def test_generic_block_locks_optimizer_readonly_and_restores_after(self):
        def probe_write(opt_ws: Path, obs: dict):
            if os.geteuid() != 0:
                try:
                    (opt_ws / "ops" / "E2E" / "op_kda" / "eval.py").write_text("tamper\n")
                    obs["write_blocked"] = False
                except PermissionError:
                    obs["write_blocked"] = True

        state, info, obs = self._run_block_controller_case(probe_write, use_driver=False)
        self.assertEqual(state, "passed", f"unexpected failure: {info}")
        self.assertEqual(obs["eval_mode_during_block"] & 0o222, 0)
        self.assertEqual(obs["dir_mode_during_block"] & 0o222, 0)
        if os.geteuid() != 0:
            self.assertTrue(obs.get("write_blocked"))
        self.assertNotEqual(obs["eval_mode_after_block"] & 0o200, 0)

    def test_cell_driver_block_keeps_host_optimizer_writable_and_enforces_diff_guard(self):
        # 1. Valid new file under registration_paths passes (bytes bug fixed!).
        def add_allowed_solution(opt_ws: Path, obs: dict):
            sol = opt_ws / "ops" / "E2E" / "solutions" / "op_kda"
            sol.mkdir(parents=True, exist_ok=True)
            (sol / "kernel.py").write_text("# allowed addition\n")
            _git_commit_all(opt_ws, "add solution under ops/")

        state, info, obs = self._run_block_controller_case(add_allowed_solution, use_driver=True)
        self.assertEqual(state, "passed", f"expected ops/ addition to pass, got {info}")
        self.assertNotEqual(obs["eval_mode_during_block"] & 0o200, 0)

        # 2. Tampering with frozen eval.py inside ops/ is caught and rejected!
        def tamper_frozen_eval(opt_ws: Path, obs: dict):
            (opt_ws / "ops" / "E2E" / "op_kda" / "eval.py").write_text("# hacked\n")
            _git_commit_all(opt_ws, "tamper eval.py")

        state2, info2, _ = self._run_block_controller_case(tamper_frozen_eval, use_driver=True)
        self.assertEqual(state2, "failed")
        self.assertIn("tuning changed trusted optimizer/checker", info2["error"])
        self.assertIn("modified/deleted frozen capture task files", info2["error"])


if __name__ == "__main__":
    unittest.main()
