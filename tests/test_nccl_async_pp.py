"""Linux CPU tests for the opt-in FIFO and process transport.

Each rank starts with a fresh ELF loader and uses the public C ABI only.
"""

import ctypes as C
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ptr, B, Int, Z = C.c_void_p, C.byref, C.c_int, C.c_size_t
M = 1 << 20
N = 1000000
now = time.monotonic
lib = C.CDLL(None)
folder = Path()
rank = world = 0
case = ""


def until(predicate, timeout=15):
    end = now() + timeout
    while not predicate():
        assert now() < end, "timeout"
        time.sleep(0.001)


def threads():
    names = {}
    for path in Path("/proc/self/task").glob("*/comm"):
        try:
            names[path.read_text().strip()] = path.parent
        except FileNotFoundError:
            pass
    return names


class UID(C.Structure):
    _fields_ = [("data", C.c_char * 128)]


def barrier(name):
    (folder / f"{name}.{rank}").touch()
    until(lambda: all((folder / f"{name}.{i}").exists() for i in range(world)), 60)


def check(rc):
    assert rc == 0, rc


def comm(name, root=0):
    uid, handle = UID(), ptr()
    path = folder / name
    if rank == root:
        check(lib.ncclGetUniqueId(B(uid)))
        path.with_suffix(".tmp").write_bytes(bytes(uid))
        path.with_suffix(".tmp").rename(path)
    else:
        until(path.exists)
        uid = UID.from_buffer_copy(path.read_bytes())
    check(lib.ncclCommInitRank(B(handle), world, uid, rank))
    return handle


def stream():
    s = ptr()
    check(lib.cudaStreamCreate(B(s)))
    return s


def alloc(n):
    p = ptr()
    check(lib.cudaMalloc(B(p), Z(n)))
    return p


def copy(dst, src, n, kind, s=None):
    check(lib.cudaMemcpyAsync(dst, src, Z(n), kind, s))


def read(src, n, s=None):
    buf = (C.c_ubyte * n)()
    copy(buf, src, n, 2, s)
    return bytes(buf)


def send(buf, n, peer, c, s, dt=1):
    check(lib.ncclSend(buf, Z(n), dt, peer, c, s))


def recv(buf, n, peer, c, s, dt=1):
    check(lib.ncclRecv(buf, Z(n), dt, peer, c, s))


def sync(s):
    check(lib.cudaStreamSynchronize(s))


def cycle():
    c, s = comm("cycle"), stream()
    b = C.c_int(rank)
    recv(B(b), 4, 1 - rank, c, s)
    send(B(b), 4, 1 - rank, c, s)
    t = now()
    assert lib.cudaStreamSynchronize(s) == 999
    assert now() - t < 4


def mesh():
    c, d = comm("world"), comm("second", world - 1)
    a, b = stream(), stream()
    peers = [i for i in range(world) if i != rank]
    count = 128
    outgoing = (C.c_int * (world * count))()
    incoming = (C.c_int * (world * count))()
    event = ptr()
    # Rank 1's b stream has a predecessor on a different Comm. Rank 0
    # must see no rank-1 group data before releasing that predecessor.
    gate = C.c_int(27)
    if rank == 1:
        recv(B(gate), 4, 0, d, b)
    check(lib.cudaEventCreate(B(event)))
    check(lib.ncclGroupStart())
    check(lib.ncclGroupStart())
    for i in peers:
        for j in range(count):
            k = i * count + j
            outgoing[k] = rank * 100000 + i * 1000 + j
            send(B(outgoing, 4 * k), 4, i, c, a)
        send(None, 0, i, c, a)
    check(lib.ncclGroupEnd())
    assert lib.cudaStreamQuery(a) == 0
    for i in reversed(peers):
        for j in range(count):
            recv(B(incoming, 4 * (i * count + j)), 4, i, c, b)
        recv(None, 0, i, c, b)
    check(lib.ncclGroupEnd())
    check(lib.cudaEventRecord(event, a))
    if rank == 1:
        assert lib.cudaEventQuery(event) == lib.cudaStreamQuery(b) == 600
        (folder / "waiting").touch()
    if rank == 0:
        until((folder / "waiting").exists)
        time.sleep(0.08)
        assert lib.cudaEventQuery(event) == 600 and not incoming[count]
        separate = stream()
        send(B(gate), 4, 1, d, separate)
        sync(separate)
    check(lib.cudaEventSynchronize(event))
    sync(b)
    for i in peers:
        assert list(incoming[i * count : (i + 1) * count]) == [
            i * 100000 + rank * 1000 + j for j in range(count)
        ]
    # Exercise reductions, root-only buffers, and destination-dependent slices.
    x = (C.c_int * world)(*(10 * rank + i for i in range(world)))
    y = (C.c_int * world)()
    total = sum(10 * i for i in range(world))
    for name, extra, expected in [
        ("AllGather", (), [10 * i for i in range(world)]),
        ("AllReduce", (0,), [total]),
        ("ReduceScatter", (0,), [total + rank * world]),
        ("Broadcast", (1,), [10]),
        ("Gather", (1,), [10 * i for i in range(world)] if rank == 1 else []),
        ("Scatter", (1,), [10 + rank]),
        ("AlltoAll", (), [10 * i + rank for i in range(world)]),
    ]:
        C.memset(y, 99, C.sizeof(y))
        check(getattr(lib, "nccl" + name)(x, y, Z(1), 2, *extra, d, b))
        sync(b)
        assert list(y)[: len(expected)] == expected, (name, list(y), expected)
    peak = (Z * 4)()
    lib.metaops_cuda_tcp_peaks(peak)
    assert peak[0] == 64 and all(0 < v <= 64 * M for v in peak[1:]), list(peak)

    assert lib.metaops_cuda_tcp_links() == world - 1
    barrier("finish")
    check(lib.ncclCommDestroy(c))
    check(lib.ncclCommDestroy(d))


class Dim(C.Structure):
    _fields_ = [(i, C.c_uint) for i in "xyz"]


def launch(name, s, *args):
    fn = ptr(0x12340)
    lib.__cudaRegisterFunction(None, fn, None, name.encode(), 0, None, None, None, None, None)
    argv = (ptr * len(args))(*(C.addressof(a) for a in args))
    check(lib.cudaLaunchKernel(fn, Dim(1, 1, 1), Dim(1, 1, 1), argv, Z(0), s))
    for a in args:
        C.memset(B(a), 0xDB, C.sizeof(a))
    C.memset(argv, 0, C.sizeof(argv))


def kernels():
    import struct

    pack = struct.pack_into
    Long = C.c_int64
    c = comm("kernels")
    a, b = stream(), stream()
    x = alloc(16)
    if rank:
        until((folder / "submitted").exists)
        time.sleep(0.1)
        data = (Long * 2)(2, 11)
        send(data, 16, 0, c, a)
        sync(a)
    else:
        outputs = [alloc(32) for _ in range(7)]
        for dst in outputs:
            check(lib.cudaMemsetAsync(dst, 0, Z(32), b))
        copy(x, (Long * 2)(0, 1), 16, 1, a)
        recv(x, 16, 1, c, a)
        e = ptr()
        check(lib.cudaEventCreate(B(e)))
        check(lib.cudaEventRecord(e, a))
        check(lib.cudaStreamWaitEvent(b, e, 0))
        temp = (C.c_ubyte * 100000)()
        C.memset(temp, 31, len(temp))
        staged = alloc(len(temp))
        copy(staged, temp, len(temp), 1, b)
        C.memset(temp, 42, len(temp))
        # ReduceConfig + 404/504 byte OffsetCalculators + aligned tail.
        op = C.create_string_buffer(1040)
        pack("16i", op, 0, 8, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1)
        pack("ii", op, 64, 1, 2)
        pack("i", op, 368, 8)
        pack("QQ", op, 976, x.value, outputs[0].value)
        pack("B", op, 1033, 1)
        pack("i", op, 1036, 1)
        launch("reduce_kernel_sum_functor8ReduceOpIl", b, op)

        def info(p):
            t = C.create_string_buffer(212)
            pack("Qi", t, 0, p.value, 2)
            pack("i", t, 108, 1)
            pack("i", t, 208, 1)
            return t

        launch(
            "gatherTopKIl",
            b,
            info(x),
            Int(2),
            Int(1),
            Int(1),
            Int(1),
            Int(1),
            info(outputs[1]),
            Int(1),
            info(outputs[2]),
            Int(1),
        )
        op = C.create_string_buffer(560)
        pack("ii", op, 0, 1, 1)
        pack("Q", op, 504, x.value)
        pack("QQQQ", op, 528, outputs[3].value, 1, 4, 99)
        launch("_cuda_scatter_fill_internal_kernelOpaqueTypeILi8El", b, Int(1), op)
        op = C.create_string_buffer(520)
        pack("ii", op, 0, 1, 2)
        pack("ii", op, 304, 8, 8)
        pack("QQ", op, 504, outputs[4].value, x.value)
        launch("gpu_kernel_impl_nocastEUll_direct_copy_kernel_cuda", b, Int(2), op)
        launch(
            "vectorized_elementwise_kernelCUDAFunctor_addIl", b, Int(2), Long(1), (ptr * 3)(outputs[5], x, x)
        )
        meta = C.create_string_buffer(2052)
        pack("Q", meta, 0, x.value)
        for i in (1536, 2048):
            pack("i", meta, i, 2)
        launch(
            "CatArrayBatchedCopy_alignedK_contigOpaqueTypeILi8E",
            b,
            ptr(outputs[6].value),
            meta,
            (Int * 8)(2, 1, 1, 1, 1, 1, 1, 1),
            Int(0),
        )
        assert lib.cudaStreamQuery(b) == 600
        (folder / "submitted").touch()
        for dst, expected in zip(outputs, [(13,), (11,), (1,), (0, 0, 99), (2, 11), (4, 22), (2, 11)]):
            got = read(dst, len(expected) * 8, b)
            assert got == bytes((Long * len(expected))(*expected)), (expected, got)
        assert read(staged, len(temp), b) == bytes([31]) * len(temp)
        assert "metaops-ctrl" in threads()
    barrier("kernel_done")
    check(lib.ncclCommDestroy(c))


def mixed_reduce():
    # DP logging packs virtual loss and a real token count into one vector.
    c, s = comm("mixed"), stream()
    x, y = alloc(16), alloc(16)
    for out in (x, y):
        values = (C.c_float * 4)(1 + rank, 20, 100 + rank, 40)
        copy(x, B(values), 16, 1, s)
        for off in (4, 12):
            check(lib.metaops_cuda_h2d_tensor(ptr(x.value + off), Z(4), s))
        check(lib.ncclAllReduce(x, out, Z(4), 7, 0, c, s))
        sync(s)
        result = (C.c_float * 4).from_buffer_copy(read(out, 16, s))
        assert (result[0], result[2]) == (3, 201)
        assert result[1] != 20 and result[3] != 40
    barrier("mixed_done")
    check(lib.ncclCommDestroy(c))


def mixed_disagree():
    c, s = comm("disagree"), stream()
    x = alloc(8)
    copy(x, b"a" * 8, 8, 1, s)
    check(lib.metaops_cuda_h2d_tensor(ptr(x.value + 4 * rank), Z(4), s))
    check(lib.ncclAllReduce(x, x, Z(2), 7, 0, c, s))
    assert lib.cudaStreamSynchronize(s) == 999


def ranges():
    c, d = comm("ranges"), comm("small", 1)
    s, t = stream(), stream()
    peer = 1 - rank
    n = 2 * M
    block = alloc(10 * M)
    view = ptr(block.value + 37)
    dst = ptr(block.value + 4 * M + 17)
    sentinel = b"m" * n
    for i in range(3):
        copy(block, b"a" * 37 + sentinel + b"b" * 15, n + 52, 1, s)
        copy(dst, view, n, 3, s)
        assert read(dst, n, s) == sentinel
        check(lib.ncclAllReduce(view, view, Z(n // 2), 9, 0, c, s))
        copy(dst, view, n, 3, s)
        result = read(block, n + 52, s)
        assert result[:37] == b"a" * 37 and result[-15:] == b"b" * 15
        assert result[37:-15] != sentinel
        assert read(dst, 1024, s) != sentinel[:1024]
        check(lib.cudaMemsetAsync(view, 77, Z(n), s))
        assert read(view, n, s) == b"M" * n
        copy(view, sentinel, n, 1, s)
        assert read(view, n, s) == sentinel
    # Explicit TENSOR H2D carries no host pointer into the queue.
    check(lib.metaops_cuda_h2d_tensor(view, Z(n), s))
    assert read(view, 1024, s) != sentinel[:1024]
    copy(view, sentinel, n, 1, s)
    handle = ptr()
    check(lib.cublasCreate_v2(B(handle)))
    check(lib.cublasSetStream_v2(handle, s))
    check(lib.cublasSgemm_v2(handle, 0, 0, 8, 2, 1, None, None, 8, None, 1, None, view, 16))
    result = read(view, 128, s)
    assert result[:32] != sentinel[:32] and result[64:96] != sentinel[:32]
    assert result[32:64] == result[96:] == sentinel[:32]
    check(lib.cublasDestroy_v2(handle))
    n = 64 * M + 19
    src = alloc(n)
    output = alloc(2 * n)
    valid = n if rank else 213
    # Clear the dirty tail as the object padding hook does after resize_.
    check(lib.cudaMemsetAsync(src, 17, Z(n), s))
    copy(src, bytes([rank + 21]) * valid, valid, 1, s)
    if valid < n:
        check(lib.cudaMemsetAsync(ptr(src.value + valid), 0, Z(n - valid), s))
    sync(s)
    check(lib.ncclAllGather(src, output, Z(n), 1, c, s))
    barrier("large")
    msg, reply = C.c_int(51 + rank), C.c_int()
    check(lib.ncclGroupStart())
    send(B(msg), 4, peer, d, t)
    recv(B(reply), 4, peer, d, t)
    check(lib.ncclGroupEnd())
    sync(t)
    assert reply.value == 51 + peer
    sync(s)
    for i in range(2):
        buf = read(ptr(output.value + n * i), n, s)
        k = n if i else 213
        assert buf[:k] == bytes([21 + i]) * k and not any(buf[k:])
    peak = (Z * 4)()
    lib.metaops_cuda_tcp_peaks(peak)
    assert all(0 < v <= 64 * M for v in peak[1:]), list(peak)
    barrier("ranges_done")
    check(lib.ncclCommDestroy(c))
    check(lib.ncclCommDestroy(d))


def uid(name, root=0):
    path = folder / name
    if rank == root:
        u = UID()
        check(lib.ncclGetUniqueId(B(u)))
        temp = folder / (name + "-tmp")
        temp.write_bytes(bytes(u))
        temp.rename(path)
    until(path.exists, 60)
    return UID.from_buffer_copy(path.read_bytes())


def init(name):
    c = ptr()
    check(lib.ncclCommInitRank(B(c), world, uid(name), rank))
    return c


def create(fn):
    h = ptr()
    check(fn(B(h)))
    return h


def collect(c, order, marker=0):
    n = len(order)
    size, me = Int(), Int()
    check(lib.ncclCommCount(c, B(size)))
    check(lib.ncclCommUserRank(c, B(me)))
    assert (size.value, me.value) == (n, order.index(rank))
    s = create(lib.cudaStreamCreate)
    value, total, data = Int(marker + rank), Int(), (Int * n)()
    check(lib.ncclAllReduce(B(value), B(total), Z(1), 2, 0, c, s))
    check(lib.ncclAllGather(B(value), data, Z(1), 2, c, s))
    check(lib.cudaStreamSynchronize(s))
    assert list(data) == [marker + i for i in order], list(data)
    assert total.value == sum(data), total.value
    check(lib.cudaStreamDestroy(s))


def split(c, colors, keys, marker=0):
    child = ptr(123)
    color = colors[rank]
    check(lib.ncclCommSplit(c, color, keys[rank], B(child), None))
    if color < 0:
        assert child.value is None
        return
    order = sorted((i for i in range(world) if colors[i] == color), key=keys.__getitem__)
    collect(child, order, marker)
    for i, r in enumerate(order):
        g, node = Int(), Int()
        check(lib.metaops_cuda_tcp_route(child, i, B(g), B(node)))
        expected = 4 * r + 1 if case == "route" else r
        assert (g.value, node.value) == (expected, expected // 8)
    check(lib.ncclCommDestroy(child))


def scale():
    c = init("world")
    collect(c, range(world))
    split(c, [0] * world, [-i for i in range(world)], 1000)
    barrier("complete")
    check(lib.ncclCommDestroy(c))


def route():
    c = init("world")
    split(c, [1] * 4, [0] * 4)
    split(c, [-1, 2, 2, 2], [0, 7, -1, -1])
    split(c, [3, 2, 3, 2], [1, 0, 0, 0])
    barrier("complete")
    check(lib.ncclCommDestroy(c))


def scalable():
    with ThreadPoolExecutor(2) as pool:
        cs = list(pool.map(init, ["first", "second"]))
        list(pool.map(collect, cs, [range(world)] * 2, [100, 900]))
    ids = (UID * 3)(uid("one"), uid("two", 1), uid("three", 2))
    h = ptr()
    check(lib.ncclCommInitRankScalable(B(h), world, rank, 3, ids, None))
    collect(h, range(world))
    split(h, [i % 2 for i in range(world)], [-i for i in range(world)])
    assert lib.metaops_cuda_tcp_links() == world - 1
    barrier("finish")
    for group in [*cs, h]:
        check(lib.ncclCommDestroy(group))


def fault():
    c = init("world")
    collect(c, range(world))
    if case == "fork":
        check(lib.cudaSetDevice(0))
        before = len(os.listdir("/proc/self/fd"))
        pid = os.fork()
        if not pid:
            err = Int()
            ok = (
                len(os.listdir("/proc/self/fd")) <= before - 4
                and lib.ncclCommGetAsyncError(c, B(err)) == 0
                and err.value == 2
                and lib.ncclCommCount(c, B(Int())) != 0
                and lib.ncclRecv(B(Int()), Z(1), 2, 1 - rank, c, None) != 0
                and lib.cudaDeviceSynchronize() == 999
            )
            os._exit(0 if ok else 1)
        assert os.waitpid(pid, 0)[1] == 0
        collect(c, range(world), 100)
        barrier("done")
        check(lib.ncclCommDestroy(c))
        return
    if case == "abort":
        other = init("second")
        collect(other, range(world))
        if rank:
            until((folder / "posted").exists)
            check(lib.ncclCommAbort(c))
            until((folder / "observed").exists)
            return
    if rank and case not in ("race", "abort"):
        until((folder / "posted").exists)
        if case == "half":
            # The sole connected socket is idle. Truncate a header on the wire.
            for path in Path("/proc/self/fd").iterdir():
                try:
                    if not os.readlink(path).startswith("socket:"):
                        continue
                    with socket.fromfd(int(path.name), socket.AF_INET, socket.SOCK_STREAM) as sock:
                        sock.getpeername()
                        sock.sendall(b"x" * 37)
                        sock.shutdown(socket.SHUT_WR)
                        return
                except OSError:
                    continue
            raise AssertionError("no business socket")
        os.kill(os.getpid(), signal.SIGKILL)
    a, b = [create(lib.cudaStreamCreate) for _ in range(2)]
    e, done = [create(lib.cudaEventCreate) for _ in range(2)]
    buf = Int()
    if case == "abort":
        check(lib.ncclGroupStart())
        second = Int()
        check(lib.ncclRecv(B(second), Z(1), 2, 1 - rank, other, b))
    check(lib.ncclRecv(B(buf), Z(1), 2, 1 - rank, c, a))
    if case == "abort":
        check(lib.ncclGroupEnd())
    check(lib.cudaEventRecord(e, a))
    check(lib.cudaStreamWaitEvent(b, e, 0))
    check(lib.cudaEventRecord(done, b))
    assert lib.cudaEventQuery(done) == 600
    t = now()
    with ThreadPoolExecutor(8) as pool:
        waits = [
            pool.submit(fn, arg)
            for fn, arg in [
                (lib.cudaStreamSynchronize, a),
                (lib.cuStreamSynchronize, b),
                (lib.cudaEventSynchronize, done),
                (lib.cuEventSynchronize, done),
            ]
        ]
        if case == "race":
            barrier("armed")
            start = threading.Barrier(4)

            def race(fn, h):
                start.wait()
                check(fn(h))

            jobs = [
                pool.submit(race, fn, h)
                for fn, h in [
                    (lib.ncclCommAbort, c),
                    (lib.cudaEventDestroy, e),
                    (lib.ncclCommDestroy, c),
                    (lib.ncclCommAbort, c),
                ]
            ]
            for job in jobs:
                job.result(3)
        else:
            (folder / "posted").touch()
        assert all(w.result(3) == 999 for w in waits)
    assert now() - t < 4
    err = Int()
    check(lib.ncclCommGetAsyncError(c, B(err)))
    assert err.value == 2
    if case == "abort":
        check(lib.ncclCommGetAsyncError(other, B(err)))
        assert err.value == 2
        (folder / "observed").touch()
        check(lib.ncclCommDestroy(other))
    check(lib.ncclCommAbort(c))
    check(lib.cudaEventDestroy(done))
    if case != "race":
        check(lib.cudaEventDestroy(e))
    for stream in (a, b):
        check(lib.cudaStreamDestroy(stream))


def subgroup(folder, name, rank, size):
    uid, handle = UID(), ptr()
    file = folder / name
    if not rank:
        check(lib.ncclGetUniqueId(B(uid)))
        file.with_suffix(".tmp").write_bytes(bytes(uid))
        file.with_suffix(".tmp").rename(file)
    else:
        until(file.exists)
        uid = UID.from_buffer_copy(file.read_bytes())
    check(lib.ncclCommInitRank(B(handle), size, uid, rank))
    return handle


def delay(us, stream=None):
    check(lib.metaops_cuda_compute(stream, C.c_double(us)))


def frontier():
    check(lib.cudaDeviceSynchronize())
    return lib.metaops_cuda_frontier()


def timing():
    lib.metaops_cuda_frontier.restype = C.c_double
    lib.metaops_cuda_context(3, 7, -1, 2)
    p = alloc(N)
    if case == "pace":
        delay(1)
        time.sleep(0.025)
        assert frontier() == 1
        return
    if case in ("strict", "local_estimate", "eager"):
        group = subgroup(folder, "pair", rank, 2)
        delay(5 if not rank else 100)
        if case == "eager":
            op = lib.ncclSend if not rank else lib.ncclRecv
            check(op(p, N // 4, 7, 1 - rank, group, None))
            expected = 110
        else:
            check(lib.ncclAllReduce(p, p, N // 4, 7, 0, group, None))
            expected = 210 if case == "strict" or rank else 115
        assert math.isclose(frontier(), expected)
    elif case == "chain":
        if rank < 2:
            tp = subgroup(folder, "tp", rank, 2)
            if not rank:
                delay(777)
            check(lib.ncclAllReduce(p, p, N // 4, 7, 0, tp, None))
            assert math.isclose(frontier(), 789)
        if rank:
            pp = subgroup(folder, "pp", rank - 1, 2)
            stream = ptr()
            check(lib.cudaStreamCreate(B(stream)))
            op = lib.ncclSend if rank == 1 else lib.ncclRecv
            check(op(p, N // 4, 7, 2 - rank, pp, stream))
            assert math.isclose(frontier(), 894)
    elif case == "mismatch":
        tp = subgroup(folder, "bad", rank, 2)
        check(lib.ncclAllReduce(p, p, N // 4 - rank, 7, 0, tp, None))
        assert lib.cudaDeviceSynchronize() != 0
    else:
        pp = subgroup(folder, f"pair{rank % 8}", rank // 8, 2)
        delay(20 if rank >= 8 else 3)
        op = lib.ncclRecv if rank >= 8 else lib.ncclSend
        check(op(p, N // 4, 7, 1 - rank // 8, pp, None))
        assert math.isclose(frontier(), 125)
    (folder / f"done{rank}").touch()
    until(lambda: len(list(folder.glob("done*"))) == int(os.environ["WORLD_SIZE"]))


def events():
    # T01/T02/T07. Query without a synchronizing API until progress completes.
    visible = Int()
    check(lib.cudaGetDeviceCount(B(visible)))
    assert visible.value == 2
    c = comm("events")
    a, b = stream(), stream()
    data = alloc(24)
    e = create(lib.cudaEventCreate)
    for i in range(7):
        shape = (C.c_int64 * 3)(42 + i, 7, 8192)
        if rank:
            until((folder / f"ready{i}").exists)
            copy(data, shape, 24, 1, a)
            shape[0] = -1
            send(data, 24, 0, c, a)
            sync(a)
        else:
            recv(data, 24, 1, c, a)
            check(lib.cuEventRecord(e, a))
            check(lib.cudaStreamWaitEvent(b, e, 0))
            assert lib.cudaEventQuery(e) == lib.cuEventQuery(e) == lib.cuStreamQuery(b) == 600
            if not i:
                check(lib.cudaEventRecord(e, None))
                check(lib.cudaEventSynchronize(e))
                assert lib.cudaStreamQuery(b) == 600
            (folder / f"ready{i}").touch()
            until(lambda: lib.cuEventQuery(e) == lib.cudaEventQuery(e) == lib.cudaStreamQuery(b) == 0)
            assert read(data, 24, b) == bytes(shape)
    end = create(lib.cudaEventCreate)
    check(lib.cudaEventRecord(e, b))
    delay(1250, b)
    check(lib.cudaEventRecord(end, b))
    check(lib.cuEventSynchronize(end))
    elapsed = C.c_float()
    check(lib.cuEventElapsedTime(B(elapsed), e, end))
    assert elapsed.value == 1.25
    check(lib.cudaEventDestroy(end))
    check(lib.cudaEventDestroy(e))
    check(lib.cudaFreeAsync(data, b))
    check(lib.cudaDeviceSynchronize())
    barrier("complete")


def duplex():
    # T04a/c and T05. Match opposite communicator orders and grouped duplex.
    x, y = comm("x"), comm("y")
    a, b = stream(), stream()
    value, got = Int(rank + 11), Int()
    recv(B(got), 4, 1 - rank, x if rank else y, a)
    send(B(value), 4, 1 - rank, y if rank else x, b)
    sync(a)
    sync(b)
    assert got.value == 12 - rank
    values = (Int * 2)(rank + 100, rank + 200)
    out = (Int * 2)()
    check(lib.ncclGroupStart())
    for j, h in enumerate((x, y)):
        recv(B(out, 4 * j), 4, 1 - rank, h, a)
    for j, h in [(1, y), (0, x)]:
        send(B(values, 4 * j), 4, 1 - rank, h, a)
    check(lib.ncclGroupEnd())
    sync(a)
    assert list(out) == [101 - rank, 201 - rank]
    barrier("complete")


def legacy():
    u = UID()
    check(lib.ncclGetUniqueId(B(u)))
    assert bytes(u).startswith(b"tcp://" if case == "star" else b"/mops_n_")
    assert lib.metaops_cuda_compute(None, C.c_double(1)) != 0
    assert lib.metaops_cuda_tcp_links() == 0
    check(lib.cudaDeviceSynchronize())


def run(shim, folder, case, ranks, density=16):
    folder.mkdir(exist_ok=True)
    processes = []
    try:
        for i, global_rank in enumerate(ranks):
            env = {k: v for k, v in os.environ.items() if not k.startswith("METAOPS_")}
            env.update(
                LD_PRELOAD=str(shim),
                RANK=str(global_rank),
                WORLD_SIZE=str(len(ranks)),
                LOCAL_WORLD_SIZE=str(len(ranks)),
                METAOPS_NCCL_IF_IP="127.0.0.1",
            )
            if case == "star":
                env["METAOPS_NCCL_TCP"] = "1"
            elif case != "shm":
                env.update(
                    METAOPS_NCCL_TRANSPORT="async_tcp",
                    METAOPS_VISIBLE_GPUS="2",
                    METAOPS_SIM_TRACE_DIR=str(folder),
                    METAOPS_COLL_MODE=case if case in ("strict", "local_estimate") else "causal",
                    METAOPS_P2P_MODEL="eager" if case == "eager" else "rendezvous",
                    METAOPS_BIND_ADDR=f"127.0.0.{1 + i // density}",
                    METAOPS_NICS_PER_NODE="2",
                    METAOPS_RDMA_GBPS="40",
                    METAOPS_RDMA_ALPHA_US="5",
                    METAOPS_NVLINK_P2P_GBPS="100",
                    METAOPS_NVLINK_P2P_ALPHA_US="1",
                    METAOPS_TIMEOUT_MS="800" if case == "cycle" else "30000",
                    METAOPS_TIME_MODE={"pace": "paced_exec", "events": "io_replay"}.get(
                        case, "virtual_fidelity"
                    ),
                )
            with (folder / f"log{i}").open("w") as log:
                processes.append(
                    subprocess.Popen(
                        [sys.executable, "-S", __file__, str(folder), case, str(i)],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        deadline = now() + 100
        for i, proc in enumerate(processes):
            rc = proc.wait(timeout=max(0.1, deadline - now()))
            output = (folder / f"log{i}").read_text()
            assert rc == (-signal.SIGKILL if case == "kill" and i else 0), output
            if case == "pace":
                assert "unreachable=1" in output
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    return sorted(
        (e["global_rank"], e["kind"], e["start_us"], e["dur_us"], e["path"])
        for file in folder.glob("rank*.jsonl")
        for e in map(json.loads, file.read_text().splitlines())
        if e["kind"] in ("Send", "Recv", "Collective")
    )


if __name__ == "__main__":
    folder, case, rank = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    world = int(os.environ["WORLD_SIZE"])
    if case in ("shm", "star"):
        legacy()
    elif case in ("fork", "kill", "half", "race", "abort"):
        fault()
    elif case in ("chain", "pace", "rails", "strict", "local_estimate", "eager", "mismatch"):
        timing()
    else:
        actions = {
            f.__name__: f
            for f in [
                scale,
                route,
                scalable,
                events,
                cycle,
                mesh,
                duplex,
                kernels,
                ranges,
                mixed_reduce,
                mixed_disagree,
            ]
        }
        actions[case]()
else:
    import pytest

    from metaops.cuda_interposer import build_cuda_interposer

    pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux ELF, epoll and futex")

    @pytest.fixture(scope="module")
    def shim(tmp_path_factory):
        return build_cuda_interposer(tmp_path_factory.mktemp("async-shim"))

    @pytest.mark.parametrize("case", ["shm", "star", "pace"])
    def test_modes(shim, tmp_path, case):
        run(shim, tmp_path, case, [0])

    @pytest.mark.parametrize(
        "case",
        [
            "events",
            "cycle",
            "duplex",
            "kernels",
            "ranges",
            "mixed_reduce",
            "mixed_disagree",
            "fork",
            "kill",
            "half",
            "race",
            "abort",
            "mismatch",
            "strict",
            "local_estimate",
            "eager",
        ],
    )
    def test_pair(shim, tmp_path, case):
        run(shim, tmp_path, case, [0, 9] if case in ("strict", "local_estimate", "eager") else [0, 1])

    @pytest.mark.parametrize(
        "case,n", [("mesh", 4), ("route", 4), ("scalable", 8), ("scale", 65), ("scale", 128)]
    )
    def test_communicators(shim, tmp_path, case, n):
        run(shim, tmp_path, case, [4 * i + 1 for i in range(n)] if case == "route" else range(n))

    def test_causal_chain(shim, tmp_path):
        chain = run(shim, tmp_path, "chain", [1, 6, 11])
        assert len(chain) == 4 and chain[-1][2:] == (789, 105, "RDMA")

    def test_static_share(shim, tmp_path):
        a = run(shim, tmp_path / "one", "rails", range(16))
        b = run(shim, tmp_path / "two", "rails", range(16), 8)
        assert a == b and len(a) == 16
        assert all(e[2:] == (20, 105, "RDMA") for e in a)
        assert sum(N / (e[3] - 5) / 1000 for e in a if e[1] == "Send") == 80
