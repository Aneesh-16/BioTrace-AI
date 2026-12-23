"""Polite, resumable downloader with rate limiting, byte budgets and stop conditions."""
from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import requests

from common import __version__
from common.io import get_logger, sha256_file

log = get_logger(__name__)
USER_AGENT = f"BioTrace-AI/{__version__} (Ooty Hacks 2026 research project)"


class RateLimiter:
    """Spaces calls evenly; shared by all threads using one source."""

    def __init__(self, per_second: float):
        self.interval = 1.0 / per_second
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            time.sleep(start - now)


class HourlyByteBudget:
    """Blocks when the trailing-hour download volume reaches the source's media limit."""

    def __init__(self, gb_per_hour: float | None):
        self.limit = None if not gb_per_hour else gb_per_hour * 1e9
        self._log: deque = deque()
        self._lock = threading.Lock()

    def wait(self) -> None:
        while self.limit:
            with self._lock:
                cutoff = time.monotonic() - 3600
                while self._log and self._log[0][0] < cutoff:
                    self._log.popleft()
                if sum(b for _, b in self._log) < self.limit:
                    return
            log.info("media byte budget reached; pausing 30 s")
            time.sleep(30)

    def add(self, n: int) -> None:
        with self._lock:
            self._log.append((time.monotonic(), n))


class StopCondition:
    """Global storage/time limit for one collection run."""

    def __init__(self, max_gb: float | None = None, max_minutes: float | None = None):
        self.max_bytes = None if max_gb is None else max_gb * 1e9
        self.deadline = None if max_minutes is None else time.monotonic() + max_minutes * 60
        self.bytes = 0
        self._lock = threading.Lock()

    def add(self, n: int) -> None:
        with self._lock:
            self.bytes += n

    def reason(self) -> str | None:
        if self.max_bytes is not None and self.bytes >= self.max_bytes:
            return "storage limit reached"
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return "time limit reached"
        return None


@dataclass
class DownloadResult:
    url: str
    path: Path
    ok: bool
    skipped: bool = False
    bytes: int = 0
    sha256: str | None = None
    error: str | None = None


class Downloader:
    RETRY_STATUS = {429, 500, 502, 503, 504}

    def __init__(self, requests_per_second: float = 1, parallel: int = 2, gb_per_hour: float | None = None,
                 stop: StopCondition | None = None, retries: int = 4, timeout: int = 60,
                 session: requests.Session | None = None, backoff: float = 2.0):
        self.limiter = RateLimiter(requests_per_second)
        self.budget = HourlyByteBudget(gb_per_hour)
        self.parallel, self.retries, self.timeout, self.backoff = parallel, retries, timeout, backoff
        self.stop = stop or StopCondition()
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def _request(self, url: str, **kw) -> requests.Response:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            self.limiter.wait()
            try:
                r = self.session.get(url, timeout=self.timeout, **kw)
                if r.status_code not in self.RETRY_STATUS:
                    r.raise_for_status()
                    return r
                retry_after = r.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else self.backoff * 2**attempt
                last = requests.HTTPError(f"HTTP {r.status_code}")
                r.close()
            except (requests.ConnectionError, requests.Timeout) as exc:
                last, delay = exc, self.backoff * 2**attempt
            if attempt < self.retries:
                time.sleep(min(delay, 120))
        # Query strings can hold API keys, so only the path is reported.
        raise RuntimeError(f"request failed after {self.retries + 1} attempts: {url.split('?')[0]} ({type(last).__name__})")

    def get_json(self, url: str, params: dict | None = None) -> dict:
        return self._request(url, params=params).json()

    def download(self, url: str, dest: str | Path) -> DownloadResult:
        dest = Path(dest)
        if dest.exists() and dest.stat().st_size > 0:
            return DownloadResult(url, dest, True, skipped=True, bytes=dest.stat().st_size, sha256=sha256_file(dest))
        if reason := self.stop.reason():
            return DownloadResult(url, dest, False, error=reason)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        try:
            self.budget.wait()
            offset = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            try:
                r = self._request(url, headers=headers, stream=True)
            except requests.HTTPError as exc:
                if offset and exc.response is not None and exc.response.status_code == 416:
                    part.unlink()      # stale partial file: start again
                    offset, r = 0, self._request(url, stream=True)
                else:
                    raise
            resumed = offset > 0 and r.status_code == 206
            expected = r.headers.get("Content-Length")
            written = 0
            with r, open(part, "ab" if resumed else "wb") as fh:
                for chunk in r.iter_content(1 << 16):
                    fh.write(chunk)
                    written += len(chunk)
            if expected and not r.headers.get("Content-Encoding") and written != int(expected):
                raise IOError(f"incomplete download ({written}/{expected} bytes); rerun to resume")
            part.replace(dest)
            self.stop.add(written)
            self.budget.add(written)
            return DownloadResult(url, dest, True, bytes=dest.stat().st_size, sha256=sha256_file(dest))
        except (requests.RequestException, RuntimeError, OSError) as exc:
            return DownloadResult(url, dest, False, error=f"{type(exc).__name__}: {str(exc).split('?')[0]}")

    def download_many(self, jobs: list[tuple[str, Path]], label: str = "") -> list[DownloadResult]:
        unique = {str(dest): (url, dest) for url, dest in jobs}
        results: list[DownloadResult] = []
        with ThreadPoolExecutor(self.parallel) as pool:
            futures = [pool.submit(self.download, url, dest) for url, dest in unique.values()]
            for i, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                if i % 25 == 0 or i == len(futures):
                    done = sum(r.bytes for r in results if r.ok) / 1e6
                    log.info("%s %d/%d files, %.1f MB, %d failed", label, i, len(futures), done,
                             sum(not r.ok for r in results))
        return results
