"""Deprecated compatibility shim forwarding to `metaops.exec_diff_bridge`.

New code should import from `metaops.exec_diff_bridge` and use `cklxx/exec_diff`.
"""

from __future__ import annotations

from .exec_diff_bridge import DEFAULT_EXEC_DIFF_METRICS as DEFAULT_SIM_EVAL_METRICS
from .exec_diff_bridge import ExecDiffCaptureConfig as SimEvalCaptureConfig
from .exec_diff_bridge import build_group_a_capture_cmd as build_real_gpu_capture_cmd
from .exec_diff_bridge import build_group_b_capture_cmd as build_zero_gpu_capture_cmd
from .exec_diff_bridge import capture_exec_diff_bundle as capture_sim_eval_bundle
from .exec_diff_bridge import evaluate_bundle_with_exec_diff as evaluate_bundle_with_sim_evaluator
from .exec_diff_bridge import (
    main,
    validate_allowed_dirs,
)
from .exec_diff_bridge import write_exec_diff_request as write_sim_evaluator_request

__all__ = [
    "DEFAULT_SIM_EVAL_METRICS",
    "SimEvalCaptureConfig",
    "build_real_gpu_capture_cmd",
    "build_zero_gpu_capture_cmd",
    "capture_sim_eval_bundle",
    "evaluate_bundle_with_sim_evaluator",
    "main",
    "validate_allowed_dirs",
    "write_sim_evaluator_request",
]

if __name__ == "__main__":
    raise SystemExit(main())
