# Asynchronous NCCL and pipeline timing on a Zero-GPU node

Set `METAOPS_NCCL_TRANSPORT=async_tcp` before loading the Linux interposer.
Use one process per rank. Set `RANK` to the global rank even when the process
only participates in subgroups. The default listener binds to loopback.

```bash
metaops build-cuda-shim --out-dir ./build --soname-shims
mkdir -p ./trace
METAOPS_NCCL_TRANSPORT=async_tcp METAOPS_SIM_TRACE_DIR="$PWD/trace" \
  metaops cuda-run --lib-path ./build/libmetaops_cuda.so --no-control-plane-cpu -- \
  torchrun --standalone --nproc-per-node=2 workload.py
```

The switch is read once. Without it, the existing shared-memory path, automatic
multi-node selection and `METAOPS_NCCL_TCP=1` star transport retain their
selection rules. All ranks must use the same transport and build. The shim
still uses the selected CUDA Runtime ABI and the usual NVTX public API ranges.

## Stream and event completion

Each stream has a FIFO. A record publishes a new event generation. A wait
retains the generation visible at submission, so a later record or event
destruction cannot change the dependency. Runtime and Driver calls share
handles. Query returns 600 while pending, zero on success and 999 on failed
work. An unrecorded event is complete. Synchronization snapshots submitted
work. Destroying a stream retires the handle after its queue drains.

The outermost NCCL group end publishes a marker on each participating stream.
All predecessors must complete before group members can progress together.
A receive followed by its matching send on the same FIFO outside a group
can time out. Use separate streams or group the pair. Host-to-device copies
stage their input. Device-to-host copies wait for the queued read, including
the asynchronous API. Async free follows the stream.

A control launch copies the supported argument fields before returning.
An idle stream may execute immediately. A separate worker handles delayed
reductions, top-k, scatter fill, elementwise operations, direct copies and
concatenation. These decoders depend on the kernel name and argument layout.
Other launches contribute estimated time without computing tensor values.

## Process transport

A unique ID carries a coordinator endpoint, process incarnation, job epoch
and communicator ID. Registration exchanges an endpoint table. The lower
incarnation opens the persistent connection for each pair of processes.
Communicators reuse that connection. One epoll thread owns all socket writes,
including partial frames. An eventfd wakes it when a producer submits work.

Frames identify the epoch, incarnation, communicator, generation, direction,
peer and sequence. Descriptors use credits. Receivers grant payloads in
chunks of at most 256 KiB. The payload queue budget is 64 MiB. A broken
connection fails dependent communicators and wakes event and stream waiters.
After fork, the child closes inherited transport descriptors and rejects
engine operations. Use exec to start a fresh rank.

Split exchanges colors and keys across the parent. Negative colors opt out.
Equal keys retain parent order. Scalable initialization checks a digest of
the ordered ID list and rank count and uses the first ID as coordinator.
Rank tables are dynamic. The endpoint table must fit in one chunk. File
descriptor limits and quadratic connection counts also bound the job.

## Buffer reuse

Each allocation owns disjoint half-open intervals. Validity describes how to
read bytes. Role describes whether communication must carry them.

| Operation | Validity | Role |
| --- | --- | --- |
| New allocation or gap | Unknown | Unknown |
| Host write or control result | Real | Control |
| Byte memset | Fill | Unknown |
| Modeled tensor output | Virtual | Tensor |
| Device copy | Source snapshot | Source role |

A write splits overlapping intervals and replaces only the covered range.
Adjacent equal intervals merge. Free releases the map. A cached address
retains its previous state until overwritten. Use
`metaops_cuda_h2d_tensor(dst, bytes, stream)` to invalidate a reused view
without copying host bytes. Dense GEMM outputs preserve leading-dimension
padding. Host reads return zero for virtual bytes and gaps.

Large floating payloads above 64 KiB use notifications. Integer control
objects can span multiple chunks. A small floating AllReduce may mix up to
29 lanes when every rank agrees on the control mask. Conflicts fail the
communicator. For PyTorch object gathers, call
`metaops.object_hints.install_object_hints()` after importing the module.
It records the serialized length on the tensor and clears resized padding
on the current stream before the gather. This optional adapter depends on
PyTorch's private serialization helper.

## Virtual time and traces

Compute extends the stream tail. Wait takes the maximum of the tail and
the recorded finish. A successful host wait advances the calling thread's
`host_frontier_us`. Subsequent submissions inherit that lower bound even on
a new stream. Query never advances it. Read it with `metaops_cuda_frontier()`.
The existing aggregate statistics are separate from this critical path.

Causal collectives exchange readiness and link reservations before adding
the modeled rounds. Rendezvous P2P waits for both endpoints. Virtual node
and local slot are the quotient and remainder of global rank divided by
GPUs per node. A slot uses its index modulo NIC count. Static sharing divides
each NIC's bandwidth equally among its assigned slots. Remote transfers
use the slower endpoint quota and separate transmit and receive clocks.
For eight GPUs and two 40 GB/s NICs, each GPU gets 10 GB/s. A 1 MB transfer
with 5 us latency takes 105 us regardless of process placement.

Call `metaops_cuda_context(step, microbatch, checkpoint, phase)` before
submitting each schedule segment. The process-wide context is captured at
submission. Use -1 for unknown IDs and phases 1, 2 and 3 for warmup, steady
and cooldown. A nonnegative checkpoint emits a host marker. Each rank writes
`rankN.jsonl` in an existing trace directory. To measure ten step intervals
from the ends of steps 3 through 13 and merge the stream tracks, run

```bash
python -m metaops.pp_metrics ./trace --warmup 3 --steady 10 --tp 1 --perfetto merged.json
```

The report uses milliseconds. Perfetto events use microseconds. Missing
steps and mixed time modes fail validation. Exposed P2P is an estimate
based on matching communication intervals and zero-slack predecessors.

## Settings

| Variable | Default | Effect |
| --- | --- | --- |
| `METAOPS_NCCL_TRANSPORT` | unset | Select `async_tcp` explicitly |
| `METAOPS_BIND_ADDR` | 127.0.0.1 | Listener IPv4 address |
| `METAOPS_ADVERTISE_ADDR` | bind address | Reachable peer address |
| `METAOPS_JOB_EPOCH` | run ID hash or 1 | Shared numeric job identifier |
| `METAOPS_TIMEOUT_MS` | 30000 | Progress timeout |
| `METAOPS_P2P_DESC_CREDITS` | 64 | Outstanding descriptors per peer |
| `METAOPS_H2D_STAGING_BUDGET_MIB` | 64 | Large copy staging budget |
| `METAOPS_VISIBLE_GPUS` | `METAOPS_CUDA_NUM_GPUS` | Visible device count |
| `METAOPS_VIRTUAL_GPUS_PER_NODE` | 8 | Virtual node width |
| `METAOPS_NICS_PER_NODE` | 8 | 1, 2, 4 or 8 rails |
| `METAOPS_NIC_MODEL` | static_share | Fixed bandwidth quotas |
| `METAOPS_COLL_MODE` | causal | Also accepts strict or local_estimate |
| `METAOPS_P2P_MODEL` | rendezvous | Also accepts eager |
| `METAOPS_RDMA_GBPS` | 50 | Decimal GB/s per rail |
| `METAOPS_RDMA_ALPHA_US` | 5 | Remote latency |
| `METAOPS_NVLINK_P2P_GBPS` | 450 | Local bandwidth before efficiency adjustment |
| `METAOPS_NVLINK_P2P_ALPHA_US` | 1 | Local latency |
| `METAOPS_TIME_MODE` | virtual_fidelity | Also accepts paced_exec or io_replay |
| `METAOPS_PACE_SCALE` | 1 | Wall time per virtual time unit |
| `METAOPS_SIM_TRACE_DIR` | unset | Per-rank JSONL directory |
| `METAOPS_TCP_TRACE` | unset | Transport diagnostics when set |

Virtual fidelity runs without sleeping. Paced execution sleeps at host
observations and reports lateness. I/O replay labels an unpaced timeline
for an external consumer. It does not issue storage operations. Invalid
clock parameters or an unwritable trace destination can terminate the process.

## Compatibility boundary

Use homogeneous 64-bit Linux processes on a trusted network. The protocol
has no authentication or encryption. It models communication time and
control data. It does not provide hardware RDMA, full CUDA graph execution,
implicit legacy default-stream barriers or arbitrary GPU arithmetic.
Use explicit events for dependencies. InitAll and Shrink are unsupported
in this mode. The CPU tests exercise the public C ABI directly. A CUDA-built
framework is required to run a CUDA workload.
