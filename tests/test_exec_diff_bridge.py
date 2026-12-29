"""Unit tests for `metaops.exec_diff_bridge` symmetric A/B command construction & schema."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from metaops.exec_diff_bridge import (
    DEFAULT_EXEC_DIFF_METRICS,
    ExecDiffCaptureConfig,
    build_group_a_capture_cmd,
    build_group_b_capture_cmd,
    validate_allowed_dirs,
    write_exec_diff_request,
)


def test_validate_allowed_dirs_rejects_metaops_overlap() -> None:
    metaops_src_dir = Path(__file__).resolve().parent.parent / "src" / "metaops"
    with pytest.raises(ValueError, match="overlaps with metaops package directory"):
        validate_allowed_dirs([metaops_src_dir])
    with pytest.raises(ValueError, match="overlaps with metaops package directory"):
        validate_allowed_dirs([metaops_src_dir.parent.parent])


def test_build_group_a_and_b_commands_isolate_ld_preload(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    lib_dir = tmp_path / "user_lib"
    app_dir.mkdir()
    lib_dir.mkdir()
    script = app_dir / "train.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    fake_so = tmp_path / "libmetaops_cuda.so"
    fake_so.write_bytes(b"")
    out_dir = tmp_path / "bundle"

    cfg = ExecDiffCaptureConfig(
        script_path=script,
        output_dir=out_dir,
        allowed_dirs=(app_dir, lib_dir),
        runs=2,
        gpu_id="3",
        gpu_profile="h20",
        num_gpus=1,
        script_args=("--steps", "4"),
    )

    a_argv, a_env = build_group_a_capture_cmd(
        cfg,
        0,
        base_env={"PATH": "/usr/bin", "LD_PRELOAD": "/stale/lib.so"},
    )
    assert a_argv[:4] == ["nsys", "profile", "-t", "cuda,nvtx,cublas,cudnn"]
    assert str(out_dir.resolve() / "a_0") in a_argv
    assert str(out_dir.resolve() / "a_0_cw.json") in a_argv
    assert "LD_PRELOAD" not in a_env
    assert a_env["CUDA_VISIBLE_DEVICES"] == "3"
    assert "--strict" in a_argv
    assert "--no-dedupe" in a_argv
    assert f"--allowed-dirs={app_dir.resolve()}:{lib_dir.resolve()}" in a_argv
    assert a_argv[-2:] == ["--steps", "4"]

    b_argv, b_outer_env = build_group_b_capture_cmd(
        cfg,
        0,
        lib_path=fake_so,
        base_env={"PATH": "/usr/bin", "CUDA_VISIBLE_DEVICES": "3"},
    )
    assert "LD_PRELOAD" not in b_outer_env
    assert b_argv[:4] == ["nsys", "profile", "-t", "nvtx"]
    assert str(out_dir.resolve() / "b_0") in b_argv
    assert str(out_dir.resolve() / "b_0_cw.json") in b_argv
    env_idx = b_argv.index("env")
    cw_idx = b_argv.index("-m")
    assert env_idx < cw_idx
    env_tokens = b_argv[env_idx + 1 : cw_idx]
    assert any(tok == f"LD_PRELOAD={fake_so.resolve()}" for tok in env_tokens)
    assert "METAOPS_CUDA_NVTX=1" in env_tokens
    assert "METAOPS_CUDA_CONTROL_PLANE_CPU=1" in env_tokens
    assert "-u" in env_tokens and "CUDA_VISIBLE_DEVICES" in env_tokens


def test_write_exec_diff_request_symmetric_schema(tmp_path: Path) -> None:
    assert DEFAULT_EXEC_DIFF_METRICS == (
        "callwatch_stack_distance",
        "callwatch_call_order_distance",
        "nsys_structure_distance",
    )
    req = write_exec_diff_request(
        tmp_path,
        runs=2,
        thread_matcher="MatchThreadByStackSet",
        execution_matcher="MatchExecutionByNsysTimeline",
    )
    data = json.loads(req.read_text(encoding="utf-8"))
    assert data["thread_matcher"] == "MatchThreadByStackSet"
    assert data["execution_matcher"] == "MatchExecutionByNsysTimeline"
    assert data["spec"]["metric_ids"] == list(DEFAULT_EXEC_DIFF_METRICS)
    assert sum(data["spec"]["weights"]) == pytest.approx(1.0)
    assert len(data["result"]["a"]) == 2
    assert len(data["result"]["b"]) == 2
    a0 = data["result"]["a"][0]
    assert "thread_id2stack_sets" in a0["callwatch"]
    assert "row2timeline_data" in a0["nsys"]
    assert "ground_truth" not in data["result"]
