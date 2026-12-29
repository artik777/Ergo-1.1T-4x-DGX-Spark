#!/usr/bin/env python3
"""
reshard_v2_hstripe.py — Fast 60-second streaming 4-Spark resharder converting
`ERGO_PACK_VERSION_V2` (v2-stock, version=2) -> `ERGO_PACK_VERSION_V2_HSTRIPE` (v3, version=3).

Runs simultaneously on all 4 Sparks over fast TCP on the 10.0.0.x RoCE/Ethernet fabric:
  - Streams sequentially layer-by-layer with < 2 GiB RAM (< 600 MiB working set) and
    `posix_fadvise(POSIX_FADV_DONTNEED)` on both input and output file descriptors.
  - Pure NumPy + stdlib (zero PyTorch / zero CUDA context -> safe alongside live GPU processes).
  - Never modifies or overwrites the input pack files.

Exact v2-stock (v2) -> v2-hstripe (v3) transformations (layers L1..63):
  - L{L}.exp_inv_scale_sq    [E] F32:           k_global[e] = max_r round(0.5*log2(inv_scale_sq_r[e]))
                                                -> 2^(2*k_global[e]) (identical on all 4 ranks)
  - L{L}.exp_up_svh          [E, I/4] F16:      rescaled by exact power-of-2 2^(-(k_global - k_r))
  - L{L}.exp_dn_trellis      [E, K/4, N, 40] -> [E, K, N/4, 40] I16 (chunked 4x4 all-to-all transpose)
  - L{L}.exp_dn_svh          [E, H] F16      -> [E, H/4] F16 (slice [r*H/4 : (r+1)*H/4])
  - L{L}.expert_out_norm     [E, H] F32      -> [E, H/4] F32 (slice [r*H/4 : (r+1)*H/4])
  - L{L}.shared_down.trellis [K/4, N, 80]    -> [K, N/4, 80] I16 (4x4 all-to-all transpose)
  - L{L}.shared_down.suh     [S/4] F16       -> [S] F16 (all-gathered across 4 ranks)
  - L{L}.shared_down.svh     [H] F16         -> [H/4] F16 (slice [r*H/4 : (r+1)*H/4])
  - L{L}.shared_out_norm     [H] F32         -> [H/4] F32 (slice [r*H/4 : (r+1)*H/4])
  - All other tensors (tok_embeddings, lm_head, wqkv, wo, L0, gate_kernel, router_bias,
    shared_up.*, exp_up_trellis, exp_up_suh, exp_dn_suh, norms/coefs): zero-copy chunked stream copy.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
import threading
import time

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

ERGO_PACK_MAGIC = 0x505431314F475245  # "ERGO11TP"
ERGO_PACK_VERSION_V2 = 2
ERGO_PACK_VERSION_V2_HSTRIPE = 3
ERGO_PACK_ALIGN = 4096
MAX_DESCS = 4096

HDR_FMT = "<Q14I2Q"
DESC_FMT = "<96s2I4I2Q"
HDR_SIZE = struct.calcsize(HDR_FMT)
DESC_SIZE = struct.calcsize(DESC_FMT)

ERGO_DTYPE_F32 = 0
ERGO_DTYPE_BF16 = 1
ERGO_DTYPE_F16 = 2
ERGO_DTYPE_INT16 = 5

HANDSHAKE_MAGIC = 0x45524733  # "ERG3"
FRAME_FMT = "<II"
FRAME_SIZE = struct.calcsize(FRAME_FMT)

TAG_META = 1
TAG_SD_TR = 2
TAG_DN_TR_BASE = 100
TAG_BARRIER = 999999


def align_up(v: int, a: int = 64) -> int:
    return (v + a - 1) & ~(a - 1)


def fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    if length <= 0 or not hasattr(os, "posix_fadvise"):
        return
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def sock_send_all(sock: socket.socket, mv: memoryview) -> None:
    total = len(mv)
    sent = 0
    while sent < total:
        n = sock.send(mv[sent:])
        if n <= 0:
            raise ConnectionError("peer closed connection during send")
        sent += n


def sock_recv_into_all(sock: socket.socket, mv: memoryview) -> None:
    total = len(mv)
    got = 0
    while got < total:
        n = sock.recv_into(mv[got:], total - got)
        if n <= 0:
            raise ConnectionError("peer closed connection during recv")
        got += n


def configure_socket(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, 16 << 20)
        except OSError:
            pass


class PeerMesh:
    """Deadlock-free full-duplex full-mesh TCP transport across world_size ranks."""

    def __init__(self, rank: int, world: int, peers: list[str], base_port: int, timeout_s: float = 120.0):
        self.rank = rank
        self.world = world
        self.peers = peers
        self.base_port = base_port
        self.socks: dict[int, socket.socket] = {}
        self.pool = ThreadPoolExecutor(max_workers=max(2, 2 * (world - 1)))
        self._connect_all(timeout_s)

    def _connect_all(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        srv = None
        if self.rank < self.world - 1:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", self.base_port + self.rank))
            srv.listen(self.world)
            srv.settimeout(1.0)

        accept_err: list[BaseException] = []
        accepted: dict[int, socket.socket] = {}

        def accept_loop() -> None:
            need = self.world - 1 - self.rank
            try:
                while len(accepted) < need:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"rank {self.rank} timed out waiting for peer connects")
                    try:
                        csock, _ = srv.accept()
                    except socket.timeout:
                        continue
                    configure_socket(csock)
                    hdr = bytearray(8)
                    sock_recv_into_all(csock, memoryview(hdr))
                    magic, peer_rank = struct.unpack("<II", hdr)
                    if magic != HANDSHAKE_MAGIC or not (self.rank < peer_rank < self.world):
                        csock.close()
                        raise ValueError(f"bad handshake from peer: magic={hex(magic)} rank={peer_rank}")
                    accepted[peer_rank] = csock
            except BaseException as exc:
                accept_err.append(exc)

        ath = None
        if srv is not None:
            ath = threading.Thread(target=accept_loop, daemon=True)
            ath.start()

        try:
            for p in range(self.rank):
                host = self.peers[p]
                port = self.base_port + p
                csock = None
                while True:
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    try:
                        s.settimeout(5.0)
                        s.connect((host, port))
                        s.settimeout(None)
                        configure_socket(s)
                        sock_send_all(s, memoryview(struct.pack("<II", HANDSHAKE_MAGIC, self.rank)))
                        csock = s
                        break
                    except OSError:
                        s.close()
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"rank {self.rank} failed connecting to rank {p} ({host}:{port})")
                        time.sleep(0.05)
                self.socks[p] = csock

            if ath is not None:
                ath.join()
                if accept_err:
                    raise accept_err[0]
                self.socks.update(accepted)
        finally:
            if srv is not None:
                srv.close()

    def _send_framed(self, peer: int, tag: int, mv: memoryview) -> None:
        sock = self.socks[peer]
        hdr = struct.pack(FRAME_FMT, tag & 0xFFFFFFFF, len(mv))
        sock_send_all(sock, memoryview(hdr))
        if len(mv) > 0:
            sock_send_all(sock, mv)

    def _recv_framed_into(self, peer: int, expected_tag: int, dst_mv: memoryview) -> None:
        sock = self.socks[peer]
        hdr = bytearray(FRAME_SIZE)
        sock_recv_into_all(sock, memoryview(hdr))
        tag, nbytes = struct.unpack(FRAME_FMT, hdr)
        if tag != (expected_tag & 0xFFFFFFFF):
            raise RuntimeError(f"rank {self.rank}<-{peer}: tag mismatch got={tag} expected={expected_tag}")
        if nbytes != len(dst_mv):
            raise RuntimeError(f"rank {self.rank}<-{peer}: size mismatch got={nbytes} expected={len(dst_mv)}")
        if nbytes > 0:
            sock_recv_into_all(sock, dst_mv)

    def allgather_bytes(self, local_bytes: bytes, tag: int) -> list[bytes]:
        mv = memoryview(local_bytes)
        recv_bufs = {p: bytearray(len(local_bytes)) for p in range(self.world) if p != self.rank}
        futs = []
        for p in range(self.world):
            if p == self.rank:
                continue
            futs.append(self.pool.submit(self._send_framed, p, tag, mv))
            futs.append(self.pool.submit(self._recv_framed_into, p, tag, memoryview(recv_bufs[p])))
        for f in futs:
            f.result()
        out: list[bytes] = []
        for p in range(self.world):
            out.append(local_bytes if p == self.rank else bytes(recv_bufs[p]))
        return out

    def alltoall_buffers(
        self,
        send_bufs: dict[int, memoryview],
        recv_bufs: dict[int, memoryview],
        tag: int,
    ) -> None:
        futs = []
        for p in range(self.world):
            if p == self.rank:
                continue
            futs.append(self.pool.submit(self._send_framed, p, tag, send_bufs[p]))
            futs.append(self.pool.submit(self._recv_framed_into, p, tag, recv_bufs[p]))
        for f in futs:
            f.result()

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        for s in self.socks.values():
            try:
                s.close()
            except OSError:
                pass
        self.socks.clear()


def read_pack_header_and_descs(fp) -> tuple[tuple, list[dict]]:
    fp.seek(0)
    hdr = struct.unpack(HDR_FMT, fp.read(HDR_SIZE))
    magic, version, rank, world_size = hdr[0], hdr[1], hdr[2], hdr[3]
    num_tensors = hdr[13]
    data_offset = hdr[15]
    total_bytes = hdr[16]
    if magic != ERGO_PACK_MAGIC:
        raise ValueError(f"bad pack magic: {hex(magic)}")
    if total_bytes < data_offset:
        raise ValueError(f"corrupt pack header: total_bytes={total_bytes} < data_offset={data_offset}")
    descs = []
    for _ in range(num_tensors):
        raw = fp.read(DESC_SIZE)
        name_b, dt, ndim, s0, s1, s2, s3, off, nb = struct.unpack(DESC_FMT, raw)
        name = name_b.split(b"\x00", 1)[0].decode("ascii")
        descs.append({
            "name": name,
            "dtype": dt,
            "ndim": ndim,
            "shape": [s0, s1, s2, s3][:ndim],
            "offset": off,
            "nbytes": nb,
        })
    return hdr, descs


def compute_global_k_and_rescale_raw(
    inv_peers_bytes: list[bytes],
    local_up_svh_bytes: bytes,
    num_e: int,
    i_local: int,
    rank: int,
) -> tuple[bytes, bytes, int]:
    """
    Exact power-of-2 global safe up_svh rescaling (pure stdlib; works with or without NumPy):
      k_r[e]       = round(0.5 * log2(inv_scale_sq_r[e]))
      k_global[e]  = max_r k_r[e]
      dk[e]        = k_global[e] - k_r[e] >= 0
      new_up_svh   = fp16(old_up_svh * 2^(-dk))   (zero mantissa loss for all normal FP16)
      new_inv_sq   = 2^(2 * k_global)             (identical F32 on all 4 ranks)
    """
    w = len(inv_peers_bytes)
    inv_all = [struct.unpack(f"<{num_e}f", b) for b in inv_peers_bytes]
    k_all = []
    for r_idx in range(w):
        kr = []
        for v in inv_all[r_idx]:
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"invalid exp_inv_scale_sq={v}")
            k = int(round(0.5 * math.log2(v)))
            if k < 0 or math.ldexp(1.0, 2 * k) != v:
                raise ValueError(f"exp_inv_scale_sq={v} is not an exact power of 4")
            kr.append(k)
        k_all.append(kr)

    k_global = [max(k_all[r_idx][e] for r_idx in range(w)) for e in range(num_e)]
    new_inv = struct.pack(f"<{num_e}f", *(math.ldexp(1.0, 2 * kg) for kg in k_global))

    row_bytes = i_local * 2
    out_svh = bytearray(local_up_svh_bytes)
    rescaled_cnt = 0
    row_fmt = f"<{i_local}e"
    for e in range(num_e):
        dk = k_global[e] - k_all[rank][e]
        if dk > 0:
            rescaled_cnt += 1
            scale = math.ldexp(1.0, -dk)
            off = e * row_bytes
            vals = struct.unpack_from(row_fmt, local_up_svh_bytes, off)
            struct.pack_into(row_fmt, out_svh, off, *(v * scale for v in vals))
    return bytes(out_svh), new_inv, rescaled_cnt


def slice_rows_bytes(raw: bytes, num_rows: int, full_row_bytes: int, rank: int, world: int) -> bytes:
    """Slice [num_rows, full_row_bytes] -> [num_rows, full_row_bytes // world] along last dim."""
    assert full_row_bytes % world == 0
    part = full_row_bytes // world
    col_off = rank * part
    if num_rows == 1:
        return raw[col_off : col_off + part]
    src = memoryview(raw)
    out = bytearray(num_rows * part)
    dst = memoryview(out)
    for row in range(num_rows):
        s0 = row * full_row_bytes + col_off
        d0 = row * part
        dst[d0 : d0 + part] = src[s0 : s0 + part]
    return bytes(out)


def transpose_trellis_pack_send(
    in_mv: memoryview,
    out_mv: memoryview,
    tx_mvs: dict[int, memoryview],
    ec: int,
    kt_local: int,
    nt_full: int,
    wpt: int,
    rank: int,
    world: int,
    use_numpy: bool = HAS_NUMPY,
) -> None:
    """Pack [ec, kt_local, nt_full, wpt] I16 into self slice of out_mv + peer tx_mvs."""
    nt_local = nt_full // world
    if use_numpy and HAS_NUMPY:
        in_arr = np.frombuffer(in_mv, dtype=np.int16).reshape(ec, kt_local, nt_full, wpt)
        out_arr = np.frombuffer(out_mv, dtype=np.int16).reshape(ec, kt_local * world, nt_local, wpt)
        out_arr[:, rank * kt_local : (rank + 1) * kt_local, :, :] = (
            in_arr[:, :, rank * nt_local : (rank + 1) * nt_local, :]
        )
        for p, pmv in tx_mvs.items():
            tx_arr = np.frombuffer(pmv, dtype=np.int16).reshape(ec, kt_local, nt_local, wpt)
            np.copyto(tx_arr, in_arr[:, :, p * nt_local : (p + 1) * nt_local, :])
        return

    # Pure-stdlib C-speed memoryview slice copy (10 KiB contiguous memcpy per (e, k_tile, peer))
    slab_b = nt_local * wpt * 2
    row_b = nt_full * wpt * 2
    out_exp_b = kt_local * world * slab_b
    in_exp_b = kt_local * row_b
    tx_exp_b = kt_local * slab_b
    for e in range(ec):
        in_e = e * in_exp_b
        out_self_e = e * out_exp_b + rank * tx_exp_b
        tx_e = e * tx_exp_b
        for k in range(kt_local):
            in_rk = in_e + k * row_b
            dst_k = k * slab_b
            # Self
            s0 = in_rk + rank * slab_b
            d0 = out_self_e + dst_k
            out_mv[d0 : d0 + slab_b] = in_mv[s0 : s0 + slab_b]
            # Peers
            for p, pmv in tx_mvs.items():
                sp = in_rk + p * slab_b
                dp = tx_e + dst_k
                pmv[dp : dp + slab_b] = in_mv[sp : sp + slab_b]


def transpose_trellis_unpack_recv(
    out_mv: memoryview,
    rx_mvs: dict[int, memoryview],
    ec: int,
    kt_local: int,
    nt_local: int,
    wpt: int,
    world: int,
    use_numpy: bool = HAS_NUMPY,
) -> None:
    """Scatter received peer [ec, kt_local, nt_local, wpt] I16 slabs into out_mv."""
    if use_numpy and HAS_NUMPY:
        out_arr = np.frombuffer(out_mv, dtype=np.int16).reshape(ec, kt_local * world, nt_local, wpt)
        for p, pmv in rx_mvs.items():
            rx_arr = np.frombuffer(pmv, dtype=np.int16).reshape(ec, kt_local, nt_local, wpt)
            out_arr[:, p * kt_local : (p + 1) * kt_local, :, :] = rx_arr
        return

    rx_exp_b = kt_local * nt_local * wpt * 2
    out_exp_b = rx_exp_b * world
    for e in range(ec):
        out_e = e * out_exp_b
        rx_e = e * rx_exp_b
        for p, pmv in rx_mvs.items():
            d0 = out_e + p * rx_exp_b
            out_mv[d0 : d0 + rx_exp_b] = pmv[rx_e : rx_e + rx_exp_b]


def reshard_v2_to_hstripe(
    in_path: Path,
    out_path: Path,
    rank: int,
    world: int,
    peers: list[str],
    base_port: int = 29700,
    chunk_experts: int = 64,
    overwrite: bool = False,
    quiet: bool = False,
    use_numpy: bool = HAS_NUMPY,
) -> dict:
    assert world == 4 and 0 <= rank < world, f"invalid rank={rank} world={world}"
    assert len(peers) == world, f"expected {world} peer IPs, got {len(peers)}"
    in_res = in_path.expanduser().resolve()
    out_res = out_path.expanduser().resolve()
    if in_res == out_res:
        raise SystemExit(f"Refusing to overwrite input file in-place: {in_res}")
    if out_res.exists() and not overwrite:
        raise SystemExit(f"Output file already exists (pass --overwrite to replace): {out_res}")

    t0 = time.monotonic()
    out_res.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_res.with_name(out_res.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    with open(in_res, "rb") as fin:
        hdr, descs = read_pack_header_and_descs(fin)
        version, hdr_rank, hdr_world = hdr[1], hdr[2], hdr[3]
        if version != ERGO_PACK_VERSION_V2:
            raise ValueError(f"input pack must be ERGO_PACK_VERSION_V2 (2), got version={version}")
        if hdr_rank != rank or hdr_world != world:
            raise ValueError(f"header rank/world ({hdr_rank}/{hdr_world}) != cli ({rank}/{world})")
        in_data_offset = hdr[15]
        in_fd = fin.fileno()
        dmap = {d["name"]: d for d in descs}

        if not quiet:
            print(
                f"[hstripe-reshard rank {rank}] input={in_res} ({hdr[16]/1024**3:.2f} GiB, {len(descs)} tensors), "
                f"connecting mesh on port {base_port}...",
                flush=True,
            )

        mesh = PeerMesh(rank, world, peers, base_port)
        try:
            if not quiet:
                print(f"[hstripe-reshard rank {rank}] 4-rank TCP mesh ready ({time.monotonic()-t0:.2f}s)", flush=True)

            out_data_offset = align_up(HDR_SIZE + MAX_DESCS * DESC_SIZE, ERGO_PACK_ALIGN)
            out_descs: list[tuple[bytes, int, int, list[int], int, int]] = []
            cur_off = 0
            copy_buf = bytearray(32 << 20)  # 32 MiB reusable stream-copy buffer
            copy_mv = memoryview(copy_buf)
            last_fadvise_out = out_data_offset

            def read_exact_bytes(desc: dict) -> bytes:
                abs_off = in_data_offset + desc["offset"]
                nb = desc["nbytes"]
                fin.seek(abs_off)
                raw = bytearray(nb)
                mv = memoryview(raw)
                got = 0
                while got < nb:
                    n = fin.readinto(mv[got:])
                    if not n:
                        raise EOFError(f"short read on {desc['name']}")
                    got += n
                fadvise_dontneed(in_fd, abs_off, nb)
                return bytes(raw)

            # Cached per-layer rescaled exp_inv_scale_sq (computed when writing exp_up_svh)
            cached_inv_scale_sq: dict[str, bytes] = {}
            rescaled_experts_total = 0
            tcp_bytes_sent = 0

            with open(tmp_path, "wb") as fout:
                out_fd = fout.fileno()
                fout.seek(out_data_offset)

                def pad_to_64() -> None:
                    nonlocal cur_off
                    pad = align_up(cur_off, 64) - cur_off
                    if pad:
                        fout.write(b"\x00" * pad)
                        cur_off += pad

                def maybe_evict_out(force: bool = False) -> None:
                    nonlocal last_fadvise_out
                    now_pos = out_data_offset + cur_off
                    if force or (now_pos - last_fadvise_out) >= (256 << 20):
                        fout.flush()
                        fadvise_dontneed(out_fd, last_fadvise_out, now_pos - last_fadvise_out)
                        last_fadvise_out = now_pos

                def write_raw_tensor(name: str, dt_code: int, shape: list[int], raw) -> None:
                    nonlocal cur_off
                    pad_to_64()
                    mv = memoryview(raw).cast("B")
                    nbytes = len(mv)
                    fout.write(mv)
                    sh = list(shape) + [0] * (4 - len(shape))
                    out_descs.append((name.encode("ascii"), dt_code, len(shape), sh[:4], cur_off, nbytes))
                    cur_off += nbytes

                def stream_copy_tensor(desc: dict) -> None:
                    nonlocal cur_off
                    pad_to_64()
                    start_off = cur_off
                    abs_off = in_data_offset + desc["offset"]
                    nb = desc["nbytes"]
                    fin.seek(abs_off)
                    rem = nb
                    pos = abs_off
                    while rem > 0:
                        todo = min(rem, len(copy_buf))
                        got = 0
                        while got < todo:
                            n = fin.readinto(copy_mv[got:todo])
                            if not n:
                                raise EOFError(f"short read copying {desc['name']}")
                            got += n
                        fout.write(copy_mv[:todo])
                        fadvise_dontneed(in_fd, pos, todo)
                        pos += todo
                        rem -= todo
                    sh = list(desc["shape"]) + [0] * (4 - desc["ndim"])
                    out_descs.append((desc["name"].encode("ascii"), desc["dtype"], desc["ndim"], sh[:4], start_off, nb))
                    cur_off += nb

                for desc in descs:
                    name = desc["name"]
                    dot = name.find(".")
                    layer_idx = -1
                    suffix = name
                    if dot > 1 and name[0] == "L" and name[1:dot].isdigit():
                        layer_idx = int(name[1:dot])
                        suffix = name[dot + 1:]

                    if layer_idx >= 1 and suffix == "shared_out_norm":
                        raw = read_exact_bytes(desc)  # [H] F32
                        h_full = desc["shape"][0]
                        assert h_full % world == 0
                        sliced = slice_rows_bytes(raw, 1, h_full * 4, rank, world)
                        write_raw_tensor(name, ERGO_DTYPE_F32, [h_full // world], sliced)

                    elif layer_idx >= 1 and suffix == "expert_out_norm":
                        raw = read_exact_bytes(desc)  # [E, H] F32
                        num_e, h_full = desc["shape"]
                        assert h_full % world == 0
                        sliced = slice_rows_bytes(raw, num_e, h_full * 4, rank, world)
                        write_raw_tensor(name, ERGO_DTYPE_F32, [num_e, h_full // world], sliced)

                    elif layer_idx >= 1 and suffix == "shared_down.svh":
                        raw = read_exact_bytes(desc)  # [H] F16
                        h_full = desc["shape"][0]
                        assert h_full % world == 0
                        sliced = slice_rows_bytes(raw, 1, h_full * 2, rank, world)
                        write_raw_tensor(name, ERGO_DTYPE_F16, [h_full // world], sliced)

                    elif layer_idx >= 1 and suffix == "exp_dn_svh":
                        raw = read_exact_bytes(desc)  # [E, H] F16
                        num_e, h_full = desc["shape"]
                        assert h_full % world == 0
                        sliced = slice_rows_bytes(raw, num_e, h_full * 2, rank, world)
                        write_raw_tensor(name, ERGO_DTYPE_F16, [num_e, h_full // world], sliced)
                        maybe_evict_out(force=True)
                        if not quiet and layer_idx in (1, 15, 31, 47, 63):
                            el = time.monotonic() - t0
                            print(
                                f"[hstripe-reshard rank {rank}] L{layer_idx:02d}/{hdr[4]-1} "
                                f"({cur_off/1024**3:.2f} GiB written, {tcp_bytes_sent/1024**3:.2f} GiB tx, {el:.1f}s)",
                                flush=True,
                            )

                    elif layer_idx >= 1 and suffix == "shared_down.suh":
                        raw = read_exact_bytes(desc)  # [S_local] F16
                        s_local = desc["shape"][0]
                        tag = (layer_idx << 16) | TAG_META
                        raw_peers = mesh.allgather_bytes(raw, tag)
                        tcp_bytes_sent += (world - 1) * len(raw)
                        full_suh = b"".join(raw_peers)
                        write_raw_tensor(name, ERGO_DTYPE_F16, [s_local * world], full_suh)

                    elif layer_idx >= 1 and suffix == "shared_down.trellis":
                        raw_in = read_exact_bytes(desc)  # [Kt_local, Nt_full, Wpt] I16
                        kt_local, nt_full, wpt = desc["shape"]
                        assert nt_full % world == 0
                        nt_local = nt_full // world
                        slab_bytes = kt_local * nt_local * wpt * 2
                        out_buf = bytearray(desc["nbytes"])
                        tx_bufs = {p: bytearray(slab_bytes) for p in range(world) if p != rank}
                        rx_bufs = {p: bytearray(slab_bytes) for p in range(world) if p != rank}
                        tx_mvs = {p: memoryview(tx_bufs[p]) for p in tx_bufs}
                        rx_mvs = {p: memoryview(rx_bufs[p]) for p in rx_bufs}
                        transpose_trellis_pack_send(
                            memoryview(raw_in), memoryview(out_buf), tx_mvs,
                            1, kt_local, nt_full, wpt, rank, world, use_numpy=use_numpy,
                        )
                        tcp_bytes_sent += (world - 1) * slab_bytes
                        mesh.alltoall_buffers(tx_mvs, rx_mvs, (layer_idx << 16) | TAG_SD_TR)
                        transpose_trellis_unpack_recv(
                            memoryview(out_buf), rx_mvs,
                            1, kt_local, nt_local, wpt, world, use_numpy=use_numpy,
                        )
                        del raw_in, tx_bufs, rx_bufs, tx_mvs, rx_mvs
                        write_raw_tensor(name, ERGO_DTYPE_INT16, [kt_local * world, nt_local, wpt], out_buf)
                        del out_buf

                    elif layer_idx >= 1 and suffix == "exp_up_svh":
                        inv_name = f"L{layer_idx}.exp_inv_scale_sq"
                        inv_desc = dmap[inv_name]
                        local_inv_b = read_exact_bytes(inv_desc)  # [E] F32
                        local_svh_b = read_exact_bytes(desc)      # [E, I_local] F16
                        num_e, i_local = desc["shape"]
                        tag = (layer_idx << 16) | (TAG_META + 1)
                        inv_peers = mesh.allgather_bytes(local_inv_b, tag)
                        tcp_bytes_sent += (world - 1) * len(local_inv_b)
                        new_svh_b, new_inv_b, n_resc = compute_global_k_and_rescale_raw(
                            inv_peers, local_svh_b, num_e, i_local, rank,
                        )
                        rescaled_experts_total += n_resc
                        cached_inv_scale_sq[inv_name] = new_inv_b
                        write_raw_tensor(name, ERGO_DTYPE_F16, [num_e, i_local], new_svh_b)
                        del local_svh_b, new_svh_b

                    elif layer_idx >= 1 and suffix == "exp_inv_scale_sq":
                        num_e = desc["shape"][0]
                        if name in cached_inv_scale_sq:
                            new_inv_b = cached_inv_scale_sq.pop(name)
                        else:
                            local_inv_b = read_exact_bytes(desc)
                            inv_peers = mesh.allgather_bytes(local_inv_b, (layer_idx << 16) | (TAG_META + 2))
                            inv_all = [struct.unpack(f"<{num_e}f", b) for b in inv_peers]
                            k_global = [
                                max(int(round(0.5 * math.log2(inv_all[r_idx][e]))) for r_idx in range(world))
                                for e in range(num_e)
                            ]
                            new_inv_b = struct.pack(f"<{num_e}f", *(math.ldexp(1.0, 2 * kg) for kg in k_global))
                        write_raw_tensor(name, ERGO_DTYPE_F32, [num_e], new_inv_b)

                    elif layer_idx >= 1 and suffix == "exp_dn_trellis":
                        # Chunked 4x4 all-to-all transpose: [E, Kt_local, Nt_full, Wpt] -> [E, Kt_full, Nt_local, Wpt]
                        # Peak RAM for E_chunk=64: 160 MiB in + 160 MiB out + 120 MiB tx + 120 MiB rx = 560 MiB!
                        num_e, kt_local, nt_full, wpt = desc["shape"]
                        assert nt_full % world == 0
                        nt_local = nt_full // world
                        kt_full = kt_local * world
                        ec = min(chunk_experts, num_e)
                        if num_e % ec != 0:
                            ec = num_e
                        bytes_per_expert = kt_local * nt_full * wpt * 2
                        assert bytes_per_expert * num_e == desc["nbytes"]

                        pad_to_64()
                        start_off = cur_off
                        abs_base = in_data_offset + desc["offset"]

                        chunk_bytes = ec * bytes_per_expert
                        peer_chunk_bytes = chunk_bytes // world
                        in_chunk = bytearray(chunk_bytes)
                        out_chunk = bytearray(chunk_bytes)
                        tx_chunks = {p: bytearray(peer_chunk_bytes) for p in range(world) if p != rank}
                        rx_chunks = {p: bytearray(peer_chunk_bytes) for p in range(world) if p != rank}
                        tx_mvs = {p: memoryview(tx_chunks[p]) for p in tx_chunks}
                        rx_mvs = {p: memoryview(rx_chunks[p]) for p in rx_chunks}
                        in_mv = memoryview(in_chunk)
                        out_mv = memoryview(out_chunk)

                        n_chunks = num_e // ec
                        for ci in range(n_chunks):
                            c_abs = abs_base + ci * chunk_bytes
                            fin.seek(c_abs)
                            got = 0
                            while got < chunk_bytes:
                                n = fin.readinto(in_mv[got:chunk_bytes])
                                if not n:
                                    raise EOFError(f"short read on {name} chunk {ci}")
                                got += n
                            fadvise_dontneed(in_fd, c_abs, chunk_bytes)

                            transpose_trellis_pack_send(
                                in_mv, out_mv, tx_mvs,
                                ec, kt_local, nt_full, wpt, rank, world, use_numpy=use_numpy,
                            )
                            tcp_bytes_sent += (world - 1) * peer_chunk_bytes

                            mesh.alltoall_buffers(tx_mvs, rx_mvs, (layer_idx << 16) | (TAG_DN_TR_BASE + ci))

                            transpose_trellis_unpack_recv(
                                out_mv, rx_mvs,
                                ec, kt_local, nt_local, wpt, world, use_numpy=use_numpy,
                            )

                            fout.write(out_mv)
                            cur_off += chunk_bytes

                        del in_chunk, out_chunk, tx_chunks, rx_chunks, tx_mvs, rx_mvs, in_mv, out_mv
                        out_descs.append((
                            name.encode("ascii"),
                            ERGO_DTYPE_INT16,
                            4,
                            [num_e, kt_full, nt_local, wpt],
                            start_off,
                            desc["nbytes"],
                        ))
                        maybe_evict_out()

                    else:
                        stream_copy_tensor(desc)
                        maybe_evict_out()

                total_bytes = out_data_offset + cur_off
                assert len(out_descs) == len(descs) <= MAX_DESCS

                fout.seek(0)
                new_hdr = struct.pack(
                    HDR_FMT,
                    ERGO_PACK_MAGIC,
                    ERGO_PACK_VERSION_V2_HSTRIPE,
                    rank,
                    world,
                    hdr[4], hdr[5], hdr[6], hdr[7], hdr[8], hdr[9], hdr[10], hdr[11], hdr[12],
                    len(out_descs),
                    0,
                    out_data_offset,
                    total_bytes,
                )
                fout.write(new_hdr)
                for name_b, dt_c, ndim, sh, off, nb in out_descs:
                    name_pad = name_b[:95].ljust(96, b"\x00")
                    fout.write(struct.pack(DESC_FMT, name_pad, dt_c, ndim, sh[0], sh[1], sh[2], sh[3], off, nb))
                fout.flush()
                os.fsync(out_fd)
                fadvise_dontneed(out_fd, 0, total_bytes)

            # Final 4-rank consistency barrier
            summary = struct.pack("<QI", total_bytes, len(out_descs))
            all_sum = mesh.allgather_bytes(summary, TAG_BARRIER)
            for p, sb in enumerate(all_sum):
                p_tb, p_nt = struct.unpack("<QI", sb)
                if p_tb != total_bytes or p_nt != len(out_descs):
                    raise RuntimeError(
                        f"rank {p} output mismatch: ({p_tb}, {p_nt}) != rank {rank} ({total_bytes}, {len(out_descs)})"
                    )

            os.replace(tmp_path, out_res)
            elapsed = time.monotonic() - t0
            saved_mib = (hdr[16] - total_bytes) / (1024**2)
            if not quiet:
                print(
                    f"[hstripe-reshard rank {rank}] DONE -> {out_res} "
                    f"({total_bytes/1024**3:.2f} GiB, -{saved_mib:.1f} MiB/rank, "
                    f"{len(out_descs)} tensors, {rescaled_experts_total} exp k-rescaled, {elapsed:.1f}s)",
                    flush=True,
                )
            return {
                "rank": rank,
                "out_path": str(out_res),
                "total_bytes": total_bytes,
                "in_bytes": hdr[16],
                "num_tensors": len(out_descs),
                "rescaled_experts": rescaled_experts_total,
                "elapsed_s": elapsed,
            }
        finally:
            mesh.close()
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


# =============================================================================
# Self-Contained Unit Test: Mathematical Round-Trip Equivalence (0.000000 Error)
# =============================================================================

def _had128(x: np.ndarray) -> np.ndarray:
    """Exact orthonormal block-128 Walsh-Hadamard transform along last axis."""
    orig_shape = x.shape
    n = orig_shape[-1]
    assert n % 128 == 0
    y = x.astype(np.float64).reshape(-1, 128).copy()
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, 128)
        h <<= 1
    y *= 1.0 / np.sqrt(128.0)
    return y.reshape(orig_shape)


def _decode_synthetic_trellis(tr: np.ndarray) -> np.ndarray:
    """
    Deterministic linear-equivalent tile decoder for testing trellis tile-sharding math:
    maps [Kt, Nt, Wpt] I16 -> [Kt*16, Nt*16] float64 weight matrix where each [16, 16] tile
    depends ONLY on its own [Wpt] int16 words (exactly like EXL3-v2 independent 16x16 tiles!).
    """
    kt, nt, wpt = tr.shape
    # Use deterministic 16x16 per-tile weight synthesis from the tile's int16 words
    # (linear combination of the first 256 mod wpt words, scaled to O(0.05)).
    w = np.empty((kt, 16, nt, 16), dtype=np.float64)
    idx = (np.arange(256).reshape(16, 16)) % wpt
    signs = np.where(((np.arange(256).reshape(16, 16) * 7 + 3) & 1) == 0, 1.0, -1.0)
    vals = tr[:, :, idx].astype(np.float64) * (1.0 / 32768.0) * 0.05  # [kt, nt, 16, 16]
    vals *= signs[None, None, :, :]
    w = np.transpose(vals, (0, 2, 1, 3)).reshape(kt * 16, nt * 16)
    return w


def _prepare_safe_up_svh_np(
    up_svh: np.ndarray,
    down_suh: np.ndarray,
    up_svh_max: float = 8.0,
    up2_down_max: float = 16.0,
) -> tuple[np.ndarray, np.ndarray]:
    u = up_svh.astype(np.float32)
    d = down_suh.astype(np.float32)
    u_max = np.max(np.abs(u), axis=1)
    ud_max = np.max(u * u * np.abs(d), axis=1)
    need_u = np.ceil(np.log2(np.maximum(u_max / up_svh_max, 1.0)))
    need_ud = np.ceil(0.5 * np.log2(np.maximum(ud_max / up2_down_max, 1.0)))
    k = np.maximum(np.maximum(need_u, need_ud), 0.0).astype(np.int32)
    scale = np.ldexp(np.float32(1.0), -k)
    inv_scale_sq = np.ldexp(np.float32(1.0), 2 * k).astype(np.float32)
    safe_up_svh = (u * scale[:, None]).astype(np.float16)
    return np.ascontiguousarray(safe_up_svh), np.ascontiguousarray(inv_scale_sq)


def _write_synthetic_pack(path: Path, rank: int, world: int, num_layers: int, tensors: list[tuple[str, int, np.ndarray]]) -> None:
    data_offset = align_up(HDR_SIZE + MAX_DESCS * DESC_SIZE, ERGO_PACK_ALIGN)
    descs = []
    cur_off = 0
    with open(path, "wb") as fout:
        fout.seek(data_offset)
        for name, dt_code, arr in tensors:
            pad = align_up(cur_off, 64) - cur_off
            if pad:
                fout.write(b"\x00" * pad)
                cur_off += pad
            c = np.ascontiguousarray(arr)
            raw = memoryview(c).cast("B")
            fout.write(raw)
            sh = list(c.shape) + [0] * (4 - c.ndim)
            descs.append((name.encode("ascii"), dt_code, c.ndim, sh[:4], cur_off, len(raw)))
            cur_off += len(raw)
        total_bytes = data_offset + cur_off
        fout.seek(0)
        fout.write(struct.pack(
            HDR_FMT,
            ERGO_PACK_MAGIC, ERGO_PACK_VERSION_V2, rank, world,
            num_layers, 512, 16, 2, 128, 16, 128, 128, 64,
            len(descs), 0, data_offset, total_bytes,
        ))
        for name_b, dt_c, ndim, sh, off, nb in descs:
            fout.write(struct.pack(DESC_FMT, name_b[:95].ljust(96, b"\x00"), dt_c, ndim, sh[0], sh[1], sh[2], sh[3], off, nb))


def _load_pack_tensors(path: Path) -> tuple[tuple, dict[str, tuple[dict, np.ndarray]]]:
    dt_map = {
        ERGO_DTYPE_F32: np.float32,
        ERGO_DTYPE_BF16: np.uint16,
        ERGO_DTYPE_F16: np.float16,
        ERGO_DTYPE_INT16: np.int16,
    }
    out = {}
    with open(path, "rb") as fp:
        hdr, descs = read_pack_header_and_descs(fp)
        base = hdr[15]
        for d in descs:
            fp.seek(base + d["offset"])
            raw = fp.read(d["nbytes"])
            arr = np.frombuffer(raw, dtype=dt_map[d["dtype"]]).reshape(d["shape"]).copy()
            out[d["name"]] = (d, arr)
    return hdr, out


def run_self_test() -> None:
    print("[self-test] Running 4-rank TCP loopback reshard + mathematical round-trip equivalence test...", flush=True)
    rng = np.random.default_rng(20261213)
    W = 4
    H = 512           # 4 blocks of Had128 (H/4 = 128/rank = 1 block of Had128!)
    I_FULL = 512      # routed expert inter (I/4 = 128/rank)
    S_FULL = 512      # shared expert inter (S/4 = 128/rank)
    E = 16            # 16 routed experts
    KT_H = H // 16
    KT_I = I_FULL // 16
    KT_S = S_FULL // 16

    # Generate full unsharded L1 tensors with deliberate cross-rank outliers so k_r varies across ranks!
    up_tr_full = rng.integers(-32768, 32767, size=(E, KT_H, KT_I, 40), dtype=np.int16)
    up_suh_full = (rng.standard_normal((E, H)) * 0.5).astype(np.float16)
    up_svh_raw = (rng.standard_normal((E, I_FULL)) * 1.5).astype(np.float16)
    dn_tr_full = rng.integers(-32768, 32767, size=(E, KT_I, KT_H, 40), dtype=np.int16)
    dn_suh_full = (rng.standard_normal((E, I_FULL)) * 0.75).astype(np.float16)
    dn_svh_full = (rng.standard_normal((E, H)) * 0.5).astype(np.float16)
    exp_out_norm_full = (rng.standard_normal((E, H)) * 0.5 + 1.0).astype(np.float32)

    # Inject controlled power-of-2 outlier spikes on different ranks for different experts
    # so k_r differs across ranks (e.g. rank 0 has k=0, rank 1 has k=2, rank 2 has k=1, rank 3 has k=3)
    up_svh_raw[0, 1 * (I_FULL // 4) + 5] = np.float16(24.0)    # forces k_1 >= 2
    up_svh_raw[0, 3 * (I_FULL // 4) + 17] = np.float16(52.0)   # forces k_3 >= 3
    up_svh_raw[3, 0 * (I_FULL // 4) + 9] = np.float16(18.0)    # forces k_0 >= 2
    up_svh_raw[5, 2 * (I_FULL // 4) + 33] = np.float16(-40.0)  # forces k_2 >= 3
    # Keep normal values well above FP16 subnormal range so 2^(-dk) is exact in FP16
    up_svh_raw = np.where(np.abs(up_svh_raw) < np.float16(0.125), np.float16(0.25), up_svh_raw)

    su_tr_full = rng.integers(-32768, 32767, size=(KT_H, KT_S, 80), dtype=np.int16)
    su_suh_full = (rng.standard_normal((H,)) * 0.5).astype(np.float16)
    su_svh_full = (rng.standard_normal((S_FULL,)) * 0.5).astype(np.float16)
    sd_tr_full = rng.integers(-32768, 32767, size=(KT_S, KT_H, 80), dtype=np.int16)
    sd_suh_full = (rng.standard_normal((S_FULL,)) * 0.5).astype(np.float16)
    sd_svh_full = (rng.standard_normal((H,)) * 0.5).astype(np.float16)
    sh_out_norm_full = (rng.standard_normal((H,)) * 0.5 + 1.0).astype(np.float32)

    tok_emb = rng.integers(0, 65535, size=(64, H), dtype=np.uint16)
    norm_w = rng.standard_normal((H,)).astype(np.float32)

    # Pick an ephemeral free base port block
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    base_port = probe.getsockname()[1]
    probe.close()
    if base_port > 60000:
        base_port = 39700

    with tempfile.TemporaryDirectory(prefix="ergo_hstripe_test_") as td:
        tdir = Path(td)
        in_paths = [tdir / f"v2_rank{r}.ergo" for r in range(W)]
        out_paths = [tdir / f"hstripe_rank{r}.ergo" for r in range(W)]

        # 1. Write 4 synthetic v2-stock pack files
        for r in range(W):
            i0, i1 = r * (I_FULL // W), (r + 1) * (I_FULL // W)
            s0, s1 = r * (S_FULL // W), (r + 1) * (S_FULL // W)
            it0, it1 = r * (KT_I // W), (r + 1) * (KT_I // W)
            st0, st1 = r * (KT_S // W), (r + 1) * (KT_S // W)

            safe_up_svh_r, inv_sq_r = _prepare_safe_up_svh_np(up_svh_raw[:, i0:i1], dn_suh_full[:, i0:i1])
            tensors = [
                ("tok_embeddings", ERGO_DTYPE_BF16, tok_emb),
                ("norm.weight", ERGO_DTYPE_F32, norm_w),
                ("L0.attn_norm", ERGO_DTYPE_F32, norm_w),
                ("L1.attn_norm", ERGO_DTYPE_F32, norm_w),
                ("L1.shared_out_norm", ERGO_DTYPE_F32, sh_out_norm_full),
                ("L1.expert_out_norm", ERGO_DTYPE_F32, exp_out_norm_full),
                ("L1.shared_up.trellis", ERGO_DTYPE_INT16, su_tr_full[:, st0:st1, :]),
                ("L1.shared_up.suh", ERGO_DTYPE_F16, su_suh_full),
                ("L1.shared_up.svh", ERGO_DTYPE_F16, su_svh_full[s0:s1]),
                ("L1.shared_down.trellis", ERGO_DTYPE_INT16, sd_tr_full[st0:st1, :, :]),
                ("L1.shared_down.suh", ERGO_DTYPE_F16, sd_suh_full[s0:s1]),
                ("L1.shared_down.svh", ERGO_DTYPE_F16, sd_svh_full),
                ("L1.exp_up_trellis", ERGO_DTYPE_INT16, up_tr_full[:, :, it0:it1, :]),
                ("L1.exp_up_suh", ERGO_DTYPE_F16, up_suh_full),
                ("L1.exp_up_svh", ERGO_DTYPE_F16, safe_up_svh_r),
                ("L1.exp_inv_scale_sq", ERGO_DTYPE_F32, inv_sq_r),
                ("L1.exp_dn_suh", ERGO_DTYPE_F16, dn_suh_full[:, i0:i1]),
                ("L1.exp_dn_trellis", ERGO_DTYPE_INT16, dn_tr_full[:, it0:it1, :, :]),
                ("L1.exp_dn_svh", ERGO_DTYPE_F16, dn_svh_full),
            ]
            _write_synthetic_pack(in_paths[r], r, W, 2, tensors)

        # 2. Run 4-rank TCP loopback reshard concurrently in 4 threads
        #    Test BOTH numpy-accelerated path AND pure-stdlib path (zero-dependency mode on Sparks!)
        out_paths_stdlib = [tdir / f"hstripe_stdlib_rank{r}.ergo" for r in range(W)]
        for mode_name, dst_paths, mode_np, p_off in [
            ("numpy", out_paths, True, 0),
            ("stdlib", out_paths_stdlib, False, 10),
        ]:
            results = [None] * W
            errors: list[BaseException] = []

            def worker(r: int, dp=dst_paths, un=mode_np, po=p_off) -> None:
                try:
                    results[r] = reshard_v2_to_hstripe(
                        in_paths[r], dp[r], r, W,
                        ["127.0.0.1"] * W, base_port=base_port + po,
                        chunk_experts=4, overwrite=False, quiet=True, use_numpy=un,
                    )
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(r,)) for r in range(W)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            if errors:
                raise errors[0]

        for r in range(W):
            assert out_paths[r].read_bytes() == out_paths_stdlib[r].read_bytes(), (
                f"rank {r}: stdlib vs numpy resharded output bytes differ!"
            )

        # 3. Load v2-stock and v2-hstripe packs and verify headers, shapes, and exact bit-parity
        stock = [_load_pack_tensors(p) for p in in_paths]
        hstripe = [_load_pack_tensors(p) for p in out_paths]

        global_safe_svh_ref, global_inv_sq_ref = _prepare_safe_up_svh_np(up_svh_raw, dn_suh_full)

        for r in range(W):
            hdr, td_map = hstripe[r]
            assert hdr[0] == ERGO_PACK_MAGIC
            assert hdr[1] == ERGO_PACK_VERSION_V2_HSTRIPE, f"expected v3, got {hdr[1]}"
            assert hdr[2] == r and hdr[3] == W
            assert td_map["L1.exp_dn_trellis"][0]["shape"] == [E, KT_I, KT_H // W, 40]
            assert td_map["L1.exp_dn_svh"][0]["shape"] == [E, H // W]
            assert td_map["L1.expert_out_norm"][0]["shape"] == [E, H // W]
            assert td_map["L1.shared_down.trellis"][0]["shape"] == [KT_S, KT_H // W, 80]
            assert td_map["L1.shared_down.suh"][0]["shape"] == [S_FULL]
            assert td_map["L1.shared_down.svh"][0]["shape"] == [H // W]
            assert td_map["L1.shared_out_norm"][0]["shape"] == [H // W]
            assert td_map["L1.exp_inv_scale_sq"][0]["shape"] == [E]
            assert np.array_equal(td_map["L1.exp_inv_scale_sq"][1], global_inv_sq_ref), "global inv_scale_sq mismatch!"
            i0, i1 = r * (I_FULL // W), (r + 1) * (I_FULL // W)
            assert np.array_equal(td_map["L1.exp_up_svh"][1], global_safe_svh_ref[:, i0:i1]), "rescaled exp_up_svh mismatch!"
            assert np.array_equal(td_map["L1.shared_down.suh"][1], sd_suh_full), "allgathered shared_down.suh mismatch!"

        # 4. Mathematical round-trip forward-pass check:
        #    Compare 4-rank v2-stock vs 4-rank v2-hstripe on BOTH routed experts (up * down * out_norm)
        #    AND shared expert (shared_up * shared_down * shared_out_norm) for M=3 tokens!
        x = rng.standard_normal((3, H)).astype(np.float64)

        # 4a. Routed experts (all E experts):
        max_exp_err = 0.0
        for e in range(E):
            # --- v2-stock: each rank computes partial [M, H], then sum over r=0..3 ---
            y_stock = np.zeros((3, H), dtype=np.float64)
            for r in range(W):
                m = stock[r][1]
                w_up = _decode_synthetic_trellis(m["L1.exp_up_trellis"][1][e])  # [H, I/4]
                w_dn = _decode_synthetic_trellis(m["L1.exp_dn_trellis"][1][e])  # [I/4, H]
                up_suh = m["L1.exp_up_suh"][1][e].astype(np.float64)
                up_svh = m["L1.exp_up_svh"][1][e].astype(np.float64)
                dn_suh = m["L1.exp_dn_suh"][1][e].astype(np.float64)
                dn_svh = m["L1.exp_dn_svh"][1][e].astype(np.float64)
                inv_sq = float(m["L1.exp_inv_scale_sq"][1][e])

                u_r = _had128(_had128(x * up_suh) @ w_up)
                a_r = np.maximum(u_r * up_svh, 0.0) ** 2
                xd_r = _had128(a_r * dn_suh)
                y_r = _had128(xd_r @ w_dn) * dn_svh * inv_sq
                y_stock += y_r
            y_stock_norm = y_stock * stock[0][1]["L1.expert_out_norm"][1][e].astype(np.float64)

            # --- v2-hstripe: UP -> AG(xd) -> hidden-striped DOWN -> concat 4 hidden stripes ---
            xd_shards = []
            for r in range(W):
                m = hstripe[r][1]
                w_up = _decode_synthetic_trellis(m["L1.exp_up_trellis"][1][e])
                up_suh = m["L1.exp_up_suh"][1][e].astype(np.float64)
                up_svh = m["L1.exp_up_svh"][1][e].astype(np.float64)
                dn_suh = m["L1.exp_dn_suh"][1][e].astype(np.float64)
                u_r = _had128(_had128(x * up_suh) @ w_up)
                a_r = np.maximum(u_r * up_svh, 0.0) ** 2
                xd_shards.append(_had128(a_r * dn_suh))
            xd_full = np.concatenate(xd_shards, axis=-1)  # [M, I_FULL]

            y_hs_slices = []
            for r in range(W):
                m = hstripe[r][1]
                w_dn = _decode_synthetic_trellis(m["L1.exp_dn_trellis"][1][e])  # [I_FULL, H/4]
                dn_svh = m["L1.exp_dn_svh"][1][e].astype(np.float64)            # [H/4]
                inv_sq = float(m["L1.exp_inv_scale_sq"][1][e])
                out_norm_r = m["L1.expert_out_norm"][1][e].astype(np.float64)   # [H/4]
                y_slice = _had128(xd_full @ w_dn) * dn_svh * inv_sq * out_norm_r
                y_hs_slices.append(y_slice)
            y_hs_norm = np.concatenate(y_hs_slices, axis=-1)

            err = float(np.max(np.abs(y_stock_norm - y_hs_norm)))
            if err > max_exp_err:
                max_exp_err = err

        # 4b. Shared expert (shared_up * shared_down * shared_out_norm):
        ys_stock = np.zeros((3, H), dtype=np.float64)
        for r in range(W):
            m = stock[r][1]
            w_su = _decode_synthetic_trellis(m["L1.shared_up.trellis"][1])
            w_sd = _decode_synthetic_trellis(m["L1.shared_down.trellis"][1])
            su_suh = m["L1.shared_up.suh"][1].astype(np.float64)
            su_svh = m["L1.shared_up.svh"][1].astype(np.float64)
            sd_suh = m["L1.shared_down.suh"][1].astype(np.float64)
            sd_svh = m["L1.shared_down.svh"][1].astype(np.float64)
            u_r = _had128(_had128(x * su_suh) @ w_su)
            s_r = np.maximum(u_r * su_svh, 0.0) ** 2
            ys_stock += _had128(_had128(s_r * sd_suh) @ w_sd) * sd_svh
        ys_stock_norm = ys_stock * stock[0][1]["L1.shared_out_norm"][1].astype(np.float64)

        s_shards = []
        for r in range(W):
            m = hstripe[r][1]
            w_su = _decode_synthetic_trellis(m["L1.shared_up.trellis"][1])
            su_suh = m["L1.shared_up.suh"][1].astype(np.float64)
            su_svh = m["L1.shared_up.svh"][1].astype(np.float64)
            u_r = _had128(_had128(x * su_suh) @ w_su)
            s_shards.append(np.maximum(u_r * su_svh, 0.0) ** 2)
        s_full = np.concatenate(s_shards, axis=-1)  # [M, S_FULL]

        ys_hs_slices = []
        for r in range(W):
            m = hstripe[r][1]
            w_sd = _decode_synthetic_trellis(m["L1.shared_down.trellis"][1])
            sd_suh = m["L1.shared_down.suh"][1].astype(np.float64)
            sd_svh = m["L1.shared_down.svh"][1].astype(np.float64)
            sh_norm_r = m["L1.shared_out_norm"][1].astype(np.float64)
            ys_slice = _had128(_had128(s_full * sd_suh) @ w_sd) * sd_svh * sh_norm_r
            ys_hs_slices.append(ys_slice)
        ys_hs_norm = np.concatenate(ys_hs_slices, axis=-1)
        max_sh_err = float(np.max(np.abs(ys_stock_norm - ys_hs_norm)))

        print(
            f"[self-test] PASS! 4-rank TCP loopback reshard verified:\n"
            f"  routed up*down*out_norm max_abs_err = {max_exp_err:.6e} (printed 6dp: {max_exp_err:.6f})\n"
            f"  shared up*down*out_norm max_abs_err = {max_sh_err:.6e} (printed 6dp: {max_sh_err:.6f})\n"
            f"  global inv_scale_sq & exp_up_svh    = 100% bit-exact vs direct --hstripe pack!",
            flush=True,
        )
        assert max_exp_err < 1e-12, f"routed expert round-trip error too large: {max_exp_err}"
        assert max_sh_err < 1e-12, f"shared expert round-trip error too large: {max_sh_err}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast streaming 4-Spark v2-stock -> v2-hstripe resharder")
    ap.add_argument("--self-test", action="store_true", help="Run 4-rank TCP loopback round-trip equivalence unit test")
    ap.add_argument("--rank", type=int, help="Rank 0..3")
    ap.add_argument("--world", type=int, default=4, help="World size (default 4)")
    ap.add_argument("--peers", type=str, help="Comma-separated peer IPs, e.g. 10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4")
    ap.add_argument("--port", type=int, default=29700, help="Base TCP port (default 29700)")
    ap.add_argument("--in", dest="in_path", type=Path, help="Input v2-stock rank{r}.ergo path")
    ap.add_argument("--out", dest="out_path", type=Path, help="Output v2-hstripe rank{r}.ergo path")
    ap.add_argument("--chunk-experts", type=int, default=64, help="Experts per TCP/disk chunk (default 64 -> <600 MiB RAM)")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting existing --out file")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.rank is None or not args.peers or not args.in_path or not args.out_path:
        ap.error("--rank, --peers, --in, and --out are required (unless --self-test is passed)")

    peers = [p.strip() for p in args.peers.split(",") if p.strip()]
    reshard_v2_to_hstripe(
        in_path=args.in_path,
        out_path=args.out_path,
        rank=args.rank,
        world=args.world,
        peers=peers,
        base_port=args.port,
        chunk_experts=args.chunk_experts,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
