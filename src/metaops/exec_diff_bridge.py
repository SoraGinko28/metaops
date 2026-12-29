"""End-to-end symmetric A/B capture and evaluation bridge between `metaops` and `exec_diff`.

Automates the symmetric multi-run (`N >= 2`) capture protocol required by
`cklxx/exec_diff` (https://github.com/cklxx/exec_diff):

1. Keeps `LD_PRELOAD=libmetaops_cuda.so` strictly inside `env ...` *after*
   `nsys profile -t nvtx` so `nsys` itself is never hijacked.
2. Enforces `callwatch --strict --no-dedupe --allowed-dirs` isolation (unlimited
   user-code stack depth) so `metaops` internal frames never leak into user call stacks.
3. Emits an `exec-diff from-dir` compatible symmetric directory (`a_0..N-1`,
   `b_0..N-1`, plus prepared thread-keyed `request.json`) and optionally invokes
   `exec_diff` to render `report.md` and dual-track Perfetto `.json.gz` traces.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cuda_interposer import build_cuda_interposer, cuda_interposer_env

DEFAULT_EXEC_DIFF_METRICS: tuple[str, ...] = (
    "callwatch_stack_distance",
    "callwatch_call_order_distance",
    "nsys_structure_distance",
)


@dataclass(frozen=True)
class ExecDiffCaptureConfig:
    """Configuration for paired symmetric A/B capture into an `exec_diff` bundle."""

    script_path: Path
    output_dir: Path
    allowed_dirs: tuple[Path, ...] = ()
    runs: int = 2
    script_args: tuple[str, ...] = ()
    gpu_id: str = "0"
    gpu_profile: str = "h20"
    num_gpus: int = 1
    python_bin: str = field(default_factory=lambda: sys.executable)
    nsys_bin: str = "nsys"
    lib_path: Path | None = None
    prepend_soname_shims: bool = False
    control_plane_cpu: bool = True
    paced: bool = False
    export_sqlite: bool = True
    no_dedupe: bool = True
    thread_matcher: str | None = None
    execution_matcher: str | None = None
    allow_metaops_frames: bool = False
    label_a: str = "Group A (Real GPU)"
    label_b: str = "Group B (Zero-GPU)"
    extra_env: Mapping[str, str] = field(default_factory=dict)

    def resolved_allowed_dirs(self) -> tuple[Path, ...]:
        if self.allowed_dirs:
            return tuple(Path(p).resolve() for p in self.allowed_dirs)
        return (Path(self.script_path).resolve().parent,)


def validate_allowed_dirs(
    allowed_dirs: Sequence[Path],
    *,
    allow_metaops_frames: bool = False,
) -> tuple[Path, ...]:
    """Ensure `callwatch --allowed-dirs` does not accidentally track `metaops` internals."""
    resolved = tuple(Path(p).resolve() for p in allowed_dirs)
    if not resolved:
        raise ValueError("allowed_dirs must contain at least one user-workload directory")

    if not allow_metaops_frames:
        metaops_pkg_dir = Path(__file__).resolve().parent
        for d in resolved:
            if d == metaops_pkg_dir or d in metaops_pkg_dir.parents or metaops_pkg_dir in d.parents:
                raise ValueError(
                    f"callwatch allowed_dir {d} overlaps with metaops package directory "
                    f"{metaops_pkg_dir}. Isolate the user workload in a dedicated directory "
                    "so metaops internal frames do not distort callwatch metrics."
                )
    return resolved


def _callwatch_argv(
    python_bin: str,
    cw_out_path: Path,
    allowed_dirs: Sequence[Path],
    script_path: Path,
    script_args: Sequence[str],
    *,
    no_dedupe: bool = True,
) -> list[str]:
    allowed_spec = os.pathsep.join(str(d) for d in allowed_dirs)
    argv = [
        python_bin,
        "-m",
        "callwatch",
        "-q",
        "--strict",
    ]
    if no_dedupe:
        argv.append("--no-dedupe")
    argv.extend(
        [
            "--max-user-code-stack-length",
            "-1",
            "-f",
            "json",
            "-o",
            str(cw_out_path),
            f"--allowed-dirs={allowed_spec}",
            str(script_path),
            *script_args,
        ]
    )
    return argv


def build_group_a_capture_cmd(
    cfg: ExecDiffCaptureConfig,
    run_index: int,
    *,
    base_env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build `(argv, env)` for one Group A (`a_{i}`, Real-GPU CUPTI) nsys + callwatch capture."""
    allowed = validate_allowed_dirs(
        cfg.resolved_allowed_dirs(),
        allow_metaops_frames=cfg.allow_metaops_frames,
    )
    out_dir = Path(cfg.output_dir).resolve()
    nsys_prefix = out_dir / f"a_{run_index}"
    cw_out = out_dir / f"a_{run_index}_cw.json"

    env = dict(os.environ if base_env is None else base_env)
    env.update(cfg.extra_env)
    env.pop("LD_PRELOAD", None)
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)

    argv = [
        cfg.nsys_bin,
        "profile",
        "-t",
        "cuda,nvtx,cublas,cudnn",
        "--force-overwrite=true",
        "-o",
        str(nsys_prefix),
        *_callwatch_argv(
            cfg.python_bin,
            cw_out,
            allowed,
            Path(cfg.script_path).resolve(),
            cfg.script_args,
            no_dedupe=cfg.no_dedupe,
        ),
    ]
    return argv, env


def build_group_b_capture_cmd(
    cfg: ExecDiffCaptureConfig,
    run_index: int,
    *,
    lib_path: str | Path,
    base_env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build `(argv, env)` for one Group B (`b_{i}`, Zero-GPU NVTX) nsys + callwatch capture.

    Crucially, `LD_PRELOAD` and `METAOPS_*` are injected via `env ...` *after*
    `nsys profile -t nvtx` so `nsys` itself runs cleanly without `libmetaops_cuda.so`.
    """
    allowed = validate_allowed_dirs(
        cfg.resolved_allowed_dirs(),
        allow_metaops_frames=cfg.allow_metaops_frames,
    )
    out_dir = Path(cfg.output_dir).resolve()
    nsys_prefix = out_dir / f"b_{run_index}"
    cw_out = out_dir / f"b_{run_index}_cw.json"

    outer_env = dict(os.environ if base_env is None else base_env)
    outer_env.update(cfg.extra_env)
    outer_env.pop("LD_PRELOAD", None)

    inner_env = cuda_interposer_env(
        lib_path=lib_path,
        gpu_profile=cfg.gpu_profile,
        num_gpus=cfg.num_gpus,
        paced=cfg.paced,
        control_plane_cpu=cfg.control_plane_cpu,
        base_env=outer_env,
        prepend_soname_shims=cfg.prepend_soname_shims,
    )
    inner_env["METAOPS_CUDA_NVTX"] = "1"
    inner_env.pop("CUDA_VISIBLE_DEVICES", None)

    env_bin = shutil.which("env") or "/usr/bin/env"
    env_assignments: list[str] = [env_bin, "-u", "CUDA_VISIBLE_DEVICES"]
    for key in sorted(inner_env):
        val = inner_env[key]
        if outer_env.get(key) != val or key in (
            "LD_PRELOAD",
            "METAOPS_CUDA_NVTX",
            "METAOPS_CUDA_PROFILE",
            "METAOPS_CUDA_NUM_GPUS",
            "METAOPS_CUDA_CONTROL_PLANE_CPU",
        ):
            env_assignments.append(f"{key}={val}")

    argv = [
        cfg.nsys_bin,
        "profile",
        "-t",
        "nvtx",
        "--force-overwrite=true",
        "-o",
        str(nsys_prefix),
        *env_assignments,
        *_callwatch_argv(
            cfg.python_bin,
            cw_out,
            allowed,
            Path(cfg.script_path).resolve(),
            cfg.script_args,
            no_dedupe=cfg.no_dedupe,
        ),
    ]
    return argv, outer_env


def write_exec_diff_request(
    bundle_dir: str | Path,
    *,
    runs: int,
    metric_ids: tuple[str, ...] = DEFAULT_EXEC_DIFF_METRICS,
    thread_matcher: str | None = None,
    execution_matcher: str | None = None,
) -> Path:
    """Write a prepared symmetric A/B `exec_diff` `request.json` for `bundle_dir`.

    When `exec_diff` is installed and raw `a_i` / `b_i` trace files exist in
    `bundle_dir`, automatically extracts per-thread `(pid, tid)` features via
    `exec_diff.reporting.discover_request_from_dir`. Otherwise writes a valid symmetric
    `exec_diff` request skeleton ready to populate or evaluate via `exec-diff from-dir`.
    """
    root = Path(bundle_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    req_path = root / "request.json"

    try:
        from exec_diff.reporting import discover_request_from_dir, write_request_json

        result, spec, _mode = discover_request_from_dir(root, metric_ids=metric_ids)
        return write_request_json(
            req_path,
            result=result,
            spec=spec,
            thread_matcher=thread_matcher,
            execution_matcher=execution_matcher,
        )
    except (ImportError, OSError, ValueError):
        pass  # Fall back to symmetric request skeleton when exec_diff or traces are absent.

    weights = [1.0 / len(metric_ids) for _ in metric_ids]
    empty_run: dict[str, Any] = {
        "callwatch": {"thread_id2stack_sets": {}},
        "nsys": {"row2timeline_data": {}},
    }
    payload: dict[str, Any] = {
        "spec": {
            "metric_ids": list(metric_ids),
            "weights": weights,
        },
        "result": {
            "a": [dict(empty_run) for _ in range(runs)],
            "b": [dict(empty_run) for _ in range(runs)],
        },
    }
    if thread_matcher is not None:
        payload["thread_matcher"] = thread_matcher
    if execution_matcher is not None:
        payload["execution_matcher"] = execution_matcher
    req_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return req_path


def capture_exec_diff_bundle(cfg: ExecDiffCaptureConfig) -> Path:
    """Execute `N >= 2` Group A and `N >= 2` Group B captures into `cfg.output_dir`."""
    if cfg.runs < 2:
        raise ValueError(f"exec_diff requires runs >= 2, got {cfg.runs}")
    if shutil.which(cfg.nsys_bin) is None:
        raise RuntimeError(f"nsys binary not found in PATH: {cfg.nsys_bin!r}")

    out_dir = Path(cfg.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = (
        Path(cfg.lib_path).resolve()
        if cfg.lib_path is not None
        else build_cuda_interposer(build_soname_shims=cfg.prepend_soname_shims).resolve()
    )

    for idx in range(cfg.runs):
        cmd, env = build_group_a_capture_cmd(cfg, idx)
        subprocess.run(cmd, env=env, check=True)
        if cfg.export_sqlite:
            _export_nsys_sqlite(cfg.nsys_bin, out_dir / f"a_{idx}.nsys-rep")

    for idx in range(cfg.runs):
        cmd, env = build_group_b_capture_cmd(cfg, idx, lib_path=so_path)
        subprocess.run(cmd, env=env, check=True)
        if cfg.export_sqlite:
            _export_nsys_sqlite(cfg.nsys_bin, out_dir / f"b_{idx}.nsys-rep")

    write_exec_diff_request(
        out_dir,
        runs=cfg.runs,
        thread_matcher=cfg.thread_matcher,
        execution_matcher=cfg.execution_matcher,
    )
    return out_dir


def _export_nsys_sqlite(nsys_bin: str, rep_path: Path) -> Path:
    sqlite_path = rep_path.with_suffix(".sqlite")
    subprocess.run(
        [
            nsys_bin,
            "export",
            "--type=sqlite",
            "--force-overwrite=true",
            "-o",
            str(sqlite_path),
            str(rep_path),
        ],
        check=True,
    )
    return sqlite_path


def evaluate_bundle_with_exec_diff(
    bundle_dir: str | Path,
    *,
    title: str = "ExecDiff Evaluation (A vs B)",
    thread_matcher: str | None = None,
    execution_matcher: str | None = None,
    export_perfetto: bool = True,
    label_a: str = "Group A (Real GPU)",
    label_b: str = "Group B (Zero-GPU)",
    zoom_start: int | None = None,
    zoom_count: int | None = None,
) -> dict[str, Any]:
    """Run `exec_diff` directly on a symmetric `a_i/b_i` bundle and optionally export Perfetto traces."""
    try:
        from exec_diff.cli import run_from_dir
        from exec_diff.perfetto import export_perfetto_comparison
        from exec_diff.reporting import format_report_markdown
    except ImportError as exc:
        raise RuntimeError(
            "`exec_diff` is not installed in this Python environment. "
            "Install `cklxx/exec_diff` or run `exec-diff from-dir <bundle_dir>`."
        ) from exc

    root = Path(bundle_dir).resolve()
    outcome = run_from_dir(
        root,
        thread_matcher=thread_matcher,  # type: ignore[arg-type]
        execution_matcher=execution_matcher,  # type: ignore[arg-type]
        save_request_path=root / "request.json",
    )
    md_text = format_report_markdown(outcome, title=title)
    (root / "report.md").write_text(md_text, encoding="utf-8")
    (root / "report.json").write_text(
        json.dumps(outcome.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "bundle_dir": str(root),
        "is_ok": outcome.is_ok,
        "report_md": str(root / "report.md"),
        "report_json": str(root / "report.json"),
        "outcome": outcome.to_dict(),
    }

    if export_perfetto and outcome.is_ok:
        trace_a = _find_first_trace(root, "a_0")
        trace_b = _find_first_trace(root, "b_0")
        if trace_a is not None and trace_b is not None:
            full_info = export_perfetto_comparison(
                trace_a,
                trace_b,
                root / "perfetto_full.json.gz",
                label_a=label_a,
                label_b=label_b,
            )
            summary["perfetto_full"] = full_info.to_dict()
            if zoom_start is not None and zoom_count is not None:
                zoom_info = export_perfetto_comparison(
                    trace_a,
                    trace_b,
                    root / "perfetto_zoom.json.gz",
                    label_a=label_a,
                    label_b=label_b,
                    zoom_start_idx=zoom_start,
                    zoom_count=zoom_count,
                )
                summary["perfetto_zoom"] = zoom_info.to_dict()
    return summary


def _find_first_trace(root: Path, stem: str) -> Path | None:
    for ext in (".sqlite", ".nsys-rep", ".jsonl.gz", ".jsonl"):
        cand = root / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m metaops.exec_diff_bridge",
        description="Capture symmetric A/B traces and evaluate with cklxx/exec_diff.",
    )
    parser.add_argument("script", help="Path to user workload Python script.")
    parser.add_argument("-o", "--output-dir", required=True, help="Output bundle directory.")
    parser.add_argument(
        "--allowed-dir",
        action="append",
        default=[],
        help="callwatch --allowed-dirs entry (defaults to script parent directory).",
    )
    parser.add_argument("--runs", type=int, default=2, help="Runs per group (N >= 2).")
    parser.add_argument("--gpu-id", default="0", help="CUDA_VISIBLE_DEVICES for Group A runs.")
    parser.add_argument("--gpu-profile", default="h20", help="Simulated GPU hardware profile.")
    parser.add_argument("--num-gpus", type=int, default=1, help="Simulated GPU count.")
    parser.add_argument("--title", default="ExecDiff Evaluation (A vs B)", help="Markdown report title.")
    parser.add_argument(
        "--thread-matcher",
        default=None,
        help="Shared built-in two-star ThreadMatcher (e.g. MatchThreadByStackSet).",
    )
    parser.add_argument(
        "--execution-matcher",
        default=None,
        help="Shared built-in whole-row ExecutionMatcher (e.g. MatchExecutionByStackSet).",
    )
    parser.add_argument("--capture-only", action="store_true", help="Skip invoking exec_diff.")
    parser.add_argument(
        "--no-export-sqlite",
        action="store_true",
        help="Skip `nsys export --type=sqlite` (keep .nsys-rep only).",
    )
    parser.add_argument("--zoom-start", type=int, default=None, help="Perfetto zoom start index.")
    parser.add_argument("--zoom-count", type=int, default=None, help="Perfetto zoom event count.")

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        bridge_argv = raw_argv[:sep]
        fwd_args = raw_argv[sep + 1 :]
    else:
        bridge_argv = raw_argv
        fwd_args = []

    args = parser.parse_args(bridge_argv)

    cfg = ExecDiffCaptureConfig(
        script_path=Path(args.script),
        output_dir=Path(args.output_dir),
        allowed_dirs=tuple(Path(p) for p in args.allowed_dir),
        runs=args.runs,
        script_args=tuple(fwd_args),
        gpu_id=args.gpu_id,
        gpu_profile=args.gpu_profile,
        num_gpus=args.num_gpus,
        export_sqlite=not args.no_export_sqlite,
        thread_matcher=args.thread_matcher,
        execution_matcher=args.execution_matcher,
    )
    bundle = capture_exec_diff_bundle(cfg)
    if args.capture_only:
        print(json.dumps({"bundle_dir": str(bundle), "request_json": str(bundle / "request.json")}))
        return 0

    result = evaluate_bundle_with_exec_diff(
        bundle,
        title=args.title,
        thread_matcher=args.thread_matcher,
        execution_matcher=args.execution_matcher,
        zoom_start=args.zoom_start,
        zoom_count=args.zoom_count,
    )
    print(Path(result["report_md"]).read_text(encoding="utf-8"))
    return 0 if result["is_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
