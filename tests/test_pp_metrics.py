import unittest

from metaops.pp_metrics import critical_exposure, distances, intersection, union


class Metrics(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(intersection(union([(1, 4), (3, 8)]), [(0, 2), (5, 10)]), 4)

    def test_chain(self):
        def e(kind, start, duration):
            return {"kind": kind, "start_us": start, "dur_us": duration}

        self.assertAlmostEqual(
            critical_exposure(
                {
                    0: [e("Compute", 0, 4), e("Send", 4, 6)],
                    1: [e("Compute", 0, 7), e("Recv", 4, 6), e("Compute", 10, 2)],
                }
            ),
            0.003,
        )

    def test_distances(self):
        real = {
            "step_sim_ms": 2,
            "exposed_p2p_ms": 0.3,
            "comm_ms": 0.5,
            "intersection_ms": 0.1,
            "phase_bubble_pct": {"0.steady": 50},
            "ckpt_start_skew_ms": 0.1,
            "progress_error_count": 0,
        }
        result = distances(dict(real, step_sim_ms=2.2, intersection_ms=0.3), real)
        self.assertAlmostEqual(result["step_time_rel_dist"], 0.1)
        self.assertAlmostEqual(result["overlap_ratio_abs_dist"]["ms"], 0.2)
        self.assertIsNone(result["io_pattern_dist"])


def test_merge_and_validate_rank_traces(tmp_path):
    import json

    import pytest

    from metaops.pp_metrics import evaluate

    def trace(rank, mode="io_replay", count=2):
        rows = []
        for step in range(count):
            rows.append(
                json.dumps(
                    {
                        "global_rank": rank,
                        "step": step,
                        "phase": "steady",
                        "stream": 5,
                        "time_mode": mode,
                        "start_us": rank + step * 1000,
                        "dur_us": 500,
                        "kind": "Compute",
                        "error": 0,
                    }
                )
            )
        (tmp_path / f"rank{rank}.jsonl").write_text("\n".join(rows))

    trace(0)
    trace(1)
    path = tmp_path / "perfetto.json"
    metrics = evaluate(tmp_path, path, warmup=0, steady=1, tp=2)
    assert metrics["step_samples_ms"] == [1]
    assert metrics["time_mode"] == "io_replay"
    assert metrics["phase_bubble_pct"] == {"0.steady": 0}
    events = json.loads(path.read_text())["traceEvents"]
    assert [(e["pid"], e["tid"], e["ts"], e["dur"]) for e in events] == [
        (0, 5, 0, 500),
        (0, 5, 1000, 500),
        (1, 5, 1, 500),
        (1, 5, 1001, 500),
    ]
    trace(1, count=1)
    with pytest.raises(ValueError, match="incomplete step"):
        evaluate(tmp_path, warmup=0, steady=1)
    trace(1, mode="paced_exec")
    with pytest.raises(ValueError, match="mixed clock modes"):
        evaluate(tmp_path, warmup=0, steady=1)


def test_object_padding_is_one_shot_and_stream_ordered(monkeypatch):
    import ctypes
    from types import SimpleNamespace

    import torch
    import torch.distributed.distributed_c10d as c10d

    from metaops.object_hints import install_object_hints

    events = []
    tensor = SimpleNamespace(
        is_cuda=True,
        dtype=torch.uint8,
        is_contiguous=lambda: True,
        device=0,
        numel=lambda: 3,
        data_ptr=lambda: 100,
    )

    def clear(*args):
        events.append(args)
        return 0

    def gather(outputs, value):
        assert value is tensor
        events.append("gather")

    monkeypatch.setattr(c10d, "_object_to_tensor", lambda: (tensor, 3))
    monkeypatch.setattr(c10d, "all_gather", gather)
    monkeypatch.delenv("METAOPS_NCCL_TRANSPORT", raising=False)
    install_object_hints()
    assert c10d.all_gather is gather
    monkeypatch.setenv("METAOPS_NCCL_TRANSPORT", "async_tcp")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=9))
    monkeypatch.setattr(ctypes, "CDLL", lambda _: SimpleNamespace(cudaMemsetAsync=clear))
    install_object_hints()
    install_object_hints()
    value, _ = c10d._object_to_tensor()
    value.numel = lambda: 10
    c10d.all_gather([], value)
    c10d.all_gather([], value)
    assert events == [(103, 0, 7, 9), "gather", "gather"]
