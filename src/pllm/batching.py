"""Decode micro-batching settings and the batch collector (R5.7, R5.8, decisions #41, #57).

A stage may run up to B decode steps of different requests in one model call. B (max batch)
and W (window, ms) are set at the gateway and travel as gRPC metadata METADATA_KEY on the
Steps stream: the gateway puts them on its stream to Stage 0, and Stage 0 copies them onto its
stream to Stage 1. They are outside the schema, as the load time on Register is, so an older
peer ignores them. No metadata, or B = 1, is the unbatched loop, unchanged.

collect() decides what one model call takes. A message is batchable if it is a decode step:
one position, not part of a replay, with no hop delay hold. A prompt, a replay prefill or a
replay step (any message with length above 1, or replay set) always runs alone at batch 1, so
fault runs and recovery are never batched. After a batchable first message, collect() keeps
taking batchable messages until it holds B or W ms have passed since the first; W = 0 takes
only what is already waiting. The first message that is not batchable, a second step of a
request already in the batch, or a step that would take the padded size past MAX_BATCH_CELLS
ends the batch and is handed back to run next, alone if it is
not batchable; batching then resumes with the message after it.

With --batch-control the gateway reads "B W" from BATCH_FILE every faults.CONTROL_SECONDS
and, on a change, ends its stream to Stage 0, so the next step opens one with the new
setting; it then writes the applied value to its ack file, which pllm.x8 waits for. Host B
starts once and never needs a flag.
"""

import logging
import math
import queue
import threading
import time
from pathlib import Path

from pllm import config, faults

log = logging.getLogger("pllm.batching")

METADATA_KEY = "pllm-batch"
BATCH_FILE = config.REPO_ROOT / "runs" / "batch"
# Above the gateway's 14 running requests (one step in flight each), which bound B in
# practice; a larger value from a bad peer is refused, so a stage cannot allocate without bound.
MAX_BATCH = 16
# Attention pads every row of a batch to the longest, so the padded size is B x (the highest
# position + 1). A step that would take it past this many cells starts the next batch
# instead, which bounds a batch's extra memory whatever the context length.
MAX_BATCH_CELLS = 8192


def check(max_batch: int, window_ms: float) -> tuple[int, float]:
    """The setting as (B, W) if it is valid, else ValueError."""
    if not (isinstance(max_batch, int) and 1 <= max_batch <= MAX_BATCH):
        raise ValueError(f"max batch must be a whole number from 1 to {MAX_BATCH}")
    if not (math.isfinite(window_ms) and 0 <= window_ms <= 1000):
        raise ValueError("batch window must be from 0 to 1000 ms")
    return max_batch, float(window_ms)


def parse(text: str) -> tuple[int, float]:
    """Read "B W", for example "4 2"; ValueError if it is not a valid setting."""
    parts = text.split()
    if len(parts) != 2 or not parts[0].isdigit():
        raise ValueError(f"expected 'B W', got {text!r}")
    return check(int(parts[0]), float(parts[1]))


def to_metadata(max_batch: int, window_ms: float) -> tuple[tuple[str, str], ...]:
    """Stream metadata for a setting; none for B = 1, so the unbatched path sends nothing new."""
    return () if max_batch <= 1 else ((METADATA_KEY, f"{max_batch} {window_ms!r}"),)


def from_metadata(metadata) -> tuple[int, float]:
    """The setting a stream carries; (1, 0.0) when it carries none or a bad one."""
    for key, value in metadata or ():
        if key == METADATA_KEY:
            try:
                return parse(value.decode() if isinstance(value, bytes) else value)
            except ValueError:
                log.warning("ignored bad %s metadata %r", METADATA_KEY, value)
    return 1, 0.0


def batchable(item) -> bool:
    """A decode step that may share a model call: one position, not a replay, not held."""
    if not isinstance(item, tuple):
        return False  # the end of the stream
    request, release = item[0], item[4]
    return request.length == 1 and not request.replay and release is None


def collect(first, inbox: queue.Queue, max_batch: int, window_ms: float):
    """The items for one model call, starting with first, and the item to handle next
    (None for none). See the module notes for the rules."""
    batch = [first]
    if max_batch <= 1 or not batchable(first):
        return batch, None
    rids, width = {first[0].rid}, first[0].start_pos + 1
    until = time.monotonic() + window_ms / 1000
    while len(batch) < max_batch:
        left = until - time.monotonic()
        try:
            item = inbox.get(timeout=left) if left > 0 else inbox.get_nowait()
        except queue.Empty:
            break
        wider = max(width, item[0].start_pos + 1) if batchable(item) else width
        if not batchable(item) or item[0].rid in rids or (len(batch) + 1) * wider > MAX_BATCH_CELLS:
            return batch, item
        batch.append(item)
        rids.add(item[0].rid)
        width = wider
    return batch, None


def read(path: Path) -> tuple[int, float] | None:
    """The setting in the control file: (1, 0.0) if there is no file, None if it is bad."""
    try:
        return parse(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return 1, 0.0
    except (OSError, ValueError):
        return None


class BatchControl:
    """Applies the setting in the control file at run time, for the X8 sweep (pllm.x8).

    Every interval it reads the file; on a change it calls apply(B, W) and then writes the
    applied value to its ack file. A file it cannot read or parse leaves the setting as it is.
    """

    def __init__(self, apply, path: Path = BATCH_FILE, interval: float = faults.CONTROL_SECONDS):
        self.apply, self.path, self.interval = apply, Path(path), interval
        self.applied: tuple[int, float] | None = None

    def poll(self) -> None:
        value = read(self.path)
        if value is None or value == self.applied:
            return
        self.apply(*value)
        self.applied = value
        log.info("micro-batch now B %d, W %g ms", *value)
        faults.write_atomic(faults.ack_path(self.path, "gateway"), f"{value[0]} {value[1]!r}\n")

    def start(self, stop: threading.Event) -> threading.Thread:
        """Apply the file now, then poll it on a daemon thread until stop is set."""
        self.poll()

        def run():
            while not stop.wait(self.interval):
                self.poll()

        thread = threading.Thread(target=run, name="batch-control", daemon=True)
        thread.start()
        return thread
