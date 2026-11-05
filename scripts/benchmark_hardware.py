"""Measure this machine per resource: CPU, memory, disk, network, and the embedding model.

capacity.py sizes pools and stretches timeouts from core count and RAM alone,
which treats a Pi core as an i5 core. This measures what each resource
actually delivers, so hosts can be compared on the numbers that matter:

    cpu      one core (a fixed mixed Python workload: regex, JSON, hashing,
             sorting, dicts), then the same work in N processes to find how
             many cores really add throughput, and in N threads to show what
             the GIL leaves of that
    memory   sequential copy bandwidth and random-access cost over 256 MB
    disk     uncached sequential read/write, uncached random 4K reads at
             queue depth 1, flushed small-write latency, SQLite commit latency
             (WAL, synchronous=FULL) and batched insert rate; run on the drive
             that holds data/ unless --disk-dir says otherwise
    network  DNS, TCP connect and TLS handshake to a few hosts the bot talks
             to, and download throughput
    model    nomic-embed-text-v1.5 on CUDA (if present) and on CPU at full and
             single thread: posting-length and title-length texts per second

Every figure is a median of repeats. Each section also records how busy the
whole system was while it ran, since a running bot shares the machine.

    .venv/Scripts/python.exe scripts/benchmark_hardware.py
    .venv/Scripts/python.exe scripts/benchmark_hardware.py --only cpu disk --out bench.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import platform
import re
import socket
import sqlite3
import ssl
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SECTIONS = ("cpu", "memory", "disk", "network", "model")
NETWORK_HOSTS = ("discord.com", "boards-api.greenhouse.io", "api.lever.co", "www.google.com")
DOWNLOAD_URL = "https://speed.cloudflare.com/__down?bytes=25000000"


# ── helpers ───────────────────────────────────────────────────────────────────

def _median_time(fn: Callable[[], Any], repeats: int) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


class _SystemLoad:
    """Whole-system CPU busy share between enter and exit (Windows or Linux)."""

    def __init__(self) -> None:
        self.busy_pct: float | None = None

    @staticmethod
    def _sample() -> tuple[int, int] | None:
        """(busy, total) ticks since boot."""
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                return None
            as_int = lambda ft: (ft.dwHighDateTime << 32) | ft.dwLowDateTime  # noqa: E731
            total = as_int(kernel) + as_int(user)  # kernel time includes idle
            return total - as_int(idle), total
        try:
            fields = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        except (OSError, ValueError, IndexError):
            return None
        idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
        return sum(fields) - idle, sum(fields)

    def __enter__(self) -> "_SystemLoad":
        self._start = self._sample()
        return self

    def __exit__(self, *exc: object) -> None:
        end = self._sample()
        if self._start and end and end[1] > self._start[1]:
            self.busy_pct = round(100 * (end[0] - self._start[0]) / (end[1] - self._start[1]), 1)


def system_info() -> dict[str, Any]:
    from services import capacity

    name = platform.processor()
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith(("model name", "hardware", "model\t")):
                    name = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    memory = capacity.memory_limit_bytes()
    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": name,
        "logical_cpus": os.cpu_count(),
        "memory_gb": round(memory / 1024 ** 3, 1) if memory else None,
        "capacity_scale": round(capacity.scale_factor(), 3),
    }


# ── cpu ───────────────────────────────────────────────────────────────────────

_TEXT = " ".join(
    f"Senior Software Engineer {i} Toronto ON Python Kubernetes co-op intern firmware analyst" for i in range(400)
)
_PATTERN = re.compile(r"\b(?:engineer\w*|intern\w*|co-?op|analyst)\b", re.IGNORECASE)


def cpu_unit() -> int:
    """A fixed slice of the kind of work the bot's Python does: regex, JSON, hashing, sorting, dicts."""
    n = 0
    for _ in range(4):
        n += len(_PATTERN.findall(_TEXT))
        blob = json.dumps({"k": list(range(2000)), "t": _TEXT[:5000]})
        n += len(json.loads(blob)["k"])
        n += hashlib.sha1(_TEXT.encode()).digest()[0]
        xs = [((i * 2654435761) % 1000003) / 7.0 for i in range(20000)]
        xs.sort()
        d = {str(i): i for i in range(5000)}
        n += sum(d[str(i)] for i in range(0, 5000, 7))
    return n


def cpu_units(count: int) -> int:
    return sum(cpu_unit() for _ in range(count))


def _noop(_: int) -> None:
    return None


def bench_cpu() -> dict[str, Any]:
    cpu_unit()
    unit_s = _median_time(cpu_unit, 15)
    per_task = max(1, math.ceil(1.0 / unit_s))  # ~1 s of work per worker per round
    logical = os.cpu_count() or 1
    counts = sorted({n for n in (1, 2, 4, 6, 8, 12, 16, 24, 32) if n <= logical} | {logical})

    scaling: dict[int, float] = {}
    for n in counts:
        with ProcessPoolExecutor(max_workers=n) as pool:
            list(pool.map(_noop, range(n)))  # spawn cost stays out of the timing
            wall = _median_time(lambda: list(pool.map(cpu_units, [per_task] * n)), 3)
        scaling[n] = n * per_task / wall  # units per second
    single = scaling[1]

    with ThreadPoolExecutor(max_workers=logical) as pool:
        list(pool.map(_noop, range(logical)))
        wall = _median_time(lambda: list(pool.map(cpu_units, [per_task] * logical)), 3)
    threads = logical * per_task / wall

    return {
        "single_unit_ms": round(unit_s * 1000, 2),
        "single_units_per_s": round(1 / unit_s, 1),
        "process_speedup": {str(n): round(v / single, 2) for n, v in scaling.items()},
        "effective_cores": round(max(scaling.values()) / single, 2),
        "thread_speedup_all_cpus": round(threads / single, 2),
    }


# ── memory ────────────────────────────────────────────────────────────────────

def bench_memory() -> dict[str, Any]:
    import numpy as np

    size = 32 * 1024 * 1024  # float64 -> 256 MB, well past any cache
    a = np.ones(size, dtype=np.float64)
    b = np.empty_like(a)
    np.copyto(b, a)
    copy_s = _median_time(lambda: np.copyto(b, a), 7)

    idx = np.random.default_rng(0).integers(0, size, 4_000_000)
    a[idx].sum()
    gather_s = _median_time(lambda: a[idx].sum(), 7)
    return {
        "copy_gb_per_s": round(2 * a.nbytes / copy_s / 1e9, 1),  # read + write
        "random_access_ns": round(gather_s / len(idx) * 1e9, 2),
    }


# ── disk ──────────────────────────────────────────────────────────────────────

class _UnbufferedReader:
    """Reads that bypass the OS page cache: FILE_FLAG_NO_BUFFERING on Windows, O_DIRECT on Linux.

    Without this every read after the write that created the file is served
    from RAM and measures memory, not the drive. Buffers come from mmap, which
    is page-aligned, as both APIs require.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.bypasses_cache = True
        self._fd: int | None = None
        self._handle = None
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateFileW.restype = wintypes.HANDLE
            k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
            k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                     ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
            k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wintypes.DWORD]
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            generic_read, share_read, open_existing, no_buffering = 0x80000000, 0x1, 3, 0x20000000
            handle = k32.CreateFileW(str(path), generic_read, share_read, None, open_existing, no_buffering, None)
            if handle in (None, wintypes.HANDLE(-1).value):
                raise OSError(ctypes.get_last_error(), "CreateFileW failed")
            self._k32, self._handle, self._wt, self._ct = k32, handle, wintypes, ctypes
        else:
            flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
            self.bypasses_cache = hasattr(os, "O_DIRECT")
            self._fd = os.open(path, flags)

    def read_at(self, offset: int, buf: mmap.mmap) -> int:
        if self._fd is not None:
            return os.preadv(self._fd, [buf], offset)
        ct, wt = self._ct, self._wt
        if not self._k32.SetFilePointerEx(self._handle, offset, None, 0):
            raise OSError(ct.get_last_error(), "SetFilePointerEx failed")
        got = wt.DWORD(0)
        address = ct.addressof(ct.c_char.from_buffer(buf))
        if not self._k32.ReadFile(self._handle, address, len(buf), ct.byref(got), None):
            raise OSError(ct.get_last_error(), "ReadFile failed")
        return got.value

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
        elif self._handle is not None:
            self._k32.CloseHandle(self._handle)


def bench_disk(directory: Path, size_mb: int) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".hwbench.tmp"
    db_path = directory / ".hwbench.sqlite"
    block = 4 * 1024 * 1024
    blocks = max(1, size_mb * 1024 * 1024 // block)
    out: dict[str, Any] = {"directory": str(directory)}
    try:
        payload = os.urandom(block)  # incompressible, so a compressing drive cannot flatter itself
        t0 = time.perf_counter()
        with open(path, "wb", buffering=0) as fh:
            for _ in range(blocks):
                fh.write(payload)
            os.fsync(fh.fileno())
        out["seq_write_mb_per_s"] = round(blocks * block / (time.perf_counter() - t0) / 1e6)

        reader = _UnbufferedReader(path)
        try:
            out["reads_bypass_cache"] = reader.bypasses_cache
            big = mmap.mmap(-1, block)
            t0 = time.perf_counter()
            for i in range(blocks):
                reader.read_at(i * block, big)
            out["seq_read_mb_per_s"] = round(blocks * block / (time.perf_counter() - t0) / 1e6)

            small = mmap.mmap(-1, 4096)
            pages = blocks * block // 4096
            import random

            rng = random.Random(0)
            lat = []
            for _ in range(3000):
                offset = rng.randrange(pages) * 4096
                t0 = time.perf_counter()
                reader.read_at(offset, small)
                lat.append(time.perf_counter() - t0)
            out["rand_4k_read_us_p50"] = round(statistics.median(lat) * 1e6, 1)
            out["rand_4k_read_us_p99"] = round(_pct(lat, 0.99) * 1e6, 1)
            out["rand_4k_read_iops_qd1"] = round(len(lat) / sum(lat))
        finally:
            reader.close()

        lat = []
        with open(path, "ab", buffering=0) as fh:
            page = os.urandom(4096)
            for _ in range(300):
                t0 = time.perf_counter()
                fh.write(page)
                os.fsync(fh.fileno())
                lat.append(time.perf_counter() - t0)
        out["flushed_4k_write_ms_p50"] = round(statistics.median(lat) * 1000, 2)
        out["flushed_4k_write_ms_p99"] = round(_pct(lat, 0.99) * 1000, 2)

        con = sqlite3.connect(db_path, isolation_level=None)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=FULL")
            con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, url TEXT, body TEXT)")
            body = "x" * 600
            lat = []
            for i in range(400):
                t0 = time.perf_counter()
                con.execute("BEGIN")
                con.execute("INSERT INTO t (url, body) VALUES (?, ?)", (f"https://example.com/{i}", body))
                con.execute("COMMIT")
                lat.append(time.perf_counter() - t0)
            out["sqlite_commit_ms_p50"] = round(statistics.median(lat) * 1000, 2)
            out["sqlite_commit_ms_p99"] = round(_pct(lat, 0.99) * 1000, 2)

            rows = [(f"https://example.com/b{i}", body) for i in range(50_000)]
            t0 = time.perf_counter()
            con.execute("BEGIN")
            con.executemany("INSERT INTO t (url, body) VALUES (?, ?)", rows)
            con.execute("COMMIT")
            out["sqlite_batch_rows_per_s"] = round(len(rows) / (time.perf_counter() - t0))
        finally:
            con.close()
    finally:
        for p in (path, db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
    return out


# ── network ───────────────────────────────────────────────────────────────────

def bench_network() -> dict[str, Any]:
    import urllib.request

    ctx = ssl.create_default_context()
    hosts: dict[str, Any] = {}
    for host in NETWORK_HOSTS:
        dns, tcp, tls = [], [], []
        try:
            for _ in range(5):
                t0 = time.perf_counter()
                addr = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)[0][4]
                t1 = time.perf_counter()
                sock = socket.create_connection(addr[:2], timeout=10)
                t2 = time.perf_counter()
                with ctx.wrap_socket(sock, server_hostname=host):
                    t3 = time.perf_counter()
                dns.append(t1 - t0)
                tcp.append(t2 - t1)
                tls.append(t3 - t2)
            hosts[host] = {
                "dns_ms": round(statistics.median(dns) * 1000, 1),
                "tcp_connect_ms": round(statistics.median(tcp) * 1000, 1),
                "tls_handshake_ms": round(statistics.median(tls) * 1000, 1),
            }
        except OSError as exc:
            hosts[host] = {"error": f"{type(exc).__name__}: {exc}"}
    out: dict[str, Any] = {"hosts": hosts}
    try:
        t0 = time.perf_counter()
        # Cloudflare refuses urllib's default User-Agent with a 403.
        request = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "Mozilla/5.0 (hardware benchmark)"})
        with urllib.request.urlopen(request, timeout=60) as resp:
            got = 0
            while chunk := resp.read(1 << 20):
                got += len(chunk)
        out["download_mbit_per_s"] = round(got * 8 / (time.perf_counter() - t0) / 1e6, 1)
    except OSError as exc:
        out["download_error"] = f"{type(exc).__name__}: {exc}"
    return out


# ── model ─────────────────────────────────────────────────────────────────────

_SENTENCES = (
    "Design, build and maintain embedded firmware for motor control products.",
    "Collaborate with cross-functional teams to deliver features on schedule.",
    "Experience with Python, C++, and Linux development environments is required.",
    "You will analyse test data and write clear technical reports for stakeholders.",
    "We offer flexible hours, a hybrid schedule and a comprehensive benefits package.",
    "Support the validation of PCB assemblies and debug hardware in the lab.",
    "Strong communication skills and a passion for learning are essential.",
    "Currently enrolled in an engineering or computer science program.",
)


def _posting(i: int) -> str:
    """About 2,000 characters, the length the watcher embeds; varied so no two texts are equal."""
    parts, n = [], 0
    while n < 2000:
        s = _SENTENCES[(i + len(parts)) % len(_SENTENCES)] + f" (ref {i}-{len(parts)})"
        parts.append(s)
        n += len(s) + 1
    return " ".join(parts)


def _encode_rate(model: Any, texts: list[str], batch: int, sync: Callable[[], None]) -> float:
    model.encode(texts[:batch], batch_size=batch, show_progress_bar=False)
    sync()

    def run() -> None:
        model.encode(texts, batch_size=batch, show_progress_bar=False)
        sync()

    return len(texts) / _median_time(run, 3)


def bench_model() -> dict[str, Any]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from sentence_transformers import SentenceTransformer

    from services.semantic.prompts import HF_MODEL_ID, HF_MODEL_REVISION

    prefix = "search_document: "
    postings = [prefix + _posting(i) for i in range(256)]
    titles = [prefix + f"Software Engineering Intern {i} - Toronto, ON" for i in range(512)]
    out: dict[str, Any] = {}

    def load(device: str) -> tuple[Any, float]:
        t0 = time.perf_counter()
        model = SentenceTransformer(HF_MODEL_ID, revision=HF_MODEL_REVISION, trust_remote_code=True, device=device)
        return model, time.perf_counter() - t0

    if torch.cuda.is_available():
        sync = torch.cuda.synchronize
        model, load_s = load("cuda")
        single = [prefix + _posting(1000 + i) for i in range(20)]
        model.encode(single[0], show_progress_bar=False)
        sync()
        lat = []
        for text in single:
            t0 = time.perf_counter()
            model.encode(text, show_progress_bar=False)
            sync()
            lat.append(time.perf_counter() - t0)
        out["cuda"] = {
            "device": torch.cuda.get_device_name(0),
            "load_s": round(load_s, 1),
            "postings_per_s": round(_encode_rate(model, postings, 32, sync), 1),
            "titles_per_s": round(_encode_rate(model, titles, 64, sync), 1),
            "single_posting_ms": round(statistics.median(lat) * 1000, 1),
        }
        del model
        torch.cuda.empty_cache()

    model, load_s = load("cpu")
    default_threads = torch.get_num_threads()
    noop = lambda: None  # noqa: E731
    for threads in (default_threads, 1):
        torch.set_num_threads(threads)
        n_post, n_title = (64, 256) if threads > 1 else (16, 64)
        out[f"cpu_{threads}_thread{'s' if threads > 1 else ''}"] = {
            "load_s": round(load_s, 1),
            "postings_per_s": round(_encode_rate(model, postings[:n_post], 16, noop), 2),
            "titles_per_s": round(_encode_rate(model, titles[:n_title], 64, noop), 1),
        }
    torch.set_num_threads(default_threads)
    return out


# ── report ────────────────────────────────────────────────────────────────────

def _print(section: str, data: dict[str, Any], indent: str = "  ") -> None:
    for key, value in data.items():
        if isinstance(value, dict):
            print(f"{indent}{key}:")
            _print(section, value, indent + "  ")
        else:
            print(f"{indent}{key:28} {value}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=SECTIONS, help="run only these sections")
    ap.add_argument("--disk-dir", type=Path, default=ROOT / "data", help="directory on the drive to test")
    ap.add_argument("--disk-size-mb", type=int, default=1024, help="size of the sequential test file")
    ap.add_argument("--out", type=Path, help="also write the results as JSON here")
    args = ap.parse_args()

    runners: dict[str, Callable[[], dict[str, Any]]] = {
        "cpu": bench_cpu,
        "memory": bench_memory,
        "disk": lambda: bench_disk(args.disk_dir, args.disk_size_mb),
        "network": bench_network,
        "model": bench_model,
    }
    results: dict[str, Any] = {"system": system_info()}
    print("system")
    _print("system", results["system"])
    for name in args.only or SECTIONS:
        print(f"\n{name}", flush=True)
        t0 = time.perf_counter()
        with _SystemLoad() as load:
            try:
                data = runners[name]()
            except Exception as exc:  # one broken resource should not lose the rest
                data = {"error": f"{type(exc).__name__}: {exc}"}
        data["section_s"] = round(time.perf_counter() - t0, 1)
        data["system_busy_pct"] = load.busy_pct
        results[name] = data
        _print(name, data)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
