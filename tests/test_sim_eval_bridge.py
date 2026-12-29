"""Backward-compatibility tests for deprecated `metaops.sim_eval_bridge` shim."""

from __future__ import annotations

from metaops.exec_diff_bridge import (
    DEFAULT_EXEC_DIFF_METRICS,
    ExecDiffCaptureConfig,
    build_group_a_capture_cmd,
    build_group_b_capture_cmd,
    write_exec_diff_request,
)
from metaops.sim_eval_bridge import (
    DEFAULT_SIM_EVAL_METRICS,
    SimEvalCaptureConfig,
    build_real_gpu_capture_cmd,
    build_zero_gpu_capture_cmd,
    write_sim_evaluator_request,
)


def test_sim_eval_bridge_reexports_exec_diff_bridge() -> None:
    assert DEFAULT_SIM_EVAL_METRICS == DEFAULT_EXEC_DIFF_METRICS
    assert SimEvalCaptureConfig is ExecDiffCaptureConfig
    assert build_real_gpu_capture_cmd is build_group_a_capture_cmd
    assert build_zero_gpu_capture_cmd is build_group_b_capture_cmd
    assert write_sim_evaluator_request is write_exec_diff_request
