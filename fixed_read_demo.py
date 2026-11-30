"""Verify a fixed read schedule on a small synthetic SkipZFP store.

Each evaluation copies the same immutable key manifest to trusted local memory.
SkipZFP then runs normally against that copy, including selective decoding.
The recorded trace covers LocalStore GETs. This demo does not model network
timing, retries, encryption, or observable client responses.
"""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import zarr
from skipzfp import QueryOptions, query_gt
from zarr.storage import LocalStore, MemoryStore

from capture import OBJ, write


class Read(NamedTuple):
    """One completed GET as seen by the storage interface."""

    key: str
    byte_range: str | None
    received_bytes: int | None


class TracedStore(LocalStore):
    """Record all GET keys, ranges, and response lengths, including metadata."""

    def __init__(self, root: Path, *, read_only: bool = True):
        super().__init__(root, read_only=read_only)
        self.trace: list[Read] = []

    async def get(self, key, prototype=None, byte_range=None):
        value = await super().get(key, prototype=prototype, byte_range=byte_range)
        self.trace.append(
            Read(
                key,
                None if byte_range is None else repr(byte_range),
                None if value is None else len(value),
            )
        )
        return value


async def manifest(source: LocalStore) -> tuple[str, ...]:
    """List an immutable store once, before evaluating any threshold."""
    return tuple(sorted([key async for key in source.list()]))


async def copy_to_memory(source: LocalStore, keys: tuple[str, ...]) -> MemoryStore:
    """Read whole objects in manifest order into a private store."""
    objects = {}
    for key in keys:
        value = await source.get(key)
        if value is None:
            raise FileNotFoundError(f"snapshot object disappeared: {key}")
        objects[key] = value
    return MemoryStore(objects, read_only=True)


def test_data() -> np.ndarray:
    """Two time chunks, with smooth variation within each one."""
    t, y, x = (np.arange(n, dtype="float32") for n in (2 * OBJ[0], *OBJ[1:]))
    return t[:, None, None] / 16 + y[None, :, None] / 256 + x[None, None, :] / 512


def payload_cost(trace: list[Read]) -> tuple[int, int]:
    """Count payload GETs and bytes, excluding metadata reads."""
    payload = [event for event in trace if event.key.startswith("t2m/c/")]
    return len(payload), sum(event.received_bytes or 0 for event in payload)


def evaluate(path: Path) -> dict:
    """Compare the normal and fixed schedules on the same encoded data."""
    keys = asyncio.run(manifest(LocalStore(path, read_only=True)))
    # query_gt compares decoded values, so use those values for the oracle.
    decoded = zarr.open_group(LocalStore(path, read_only=True), mode="r")["t2m"][:]
    options = QueryOptions(merge_gap_blocks=4000)
    fixed_trace: tuple[Read, ...] = ()
    rows = []
    for threshold in (-2.0, 0.375, 2.5, 4.0, 6.5, 10.0):
        direct_store = TracedStore(path)
        direct = query_gt(zarr.open_group(direct_store, mode="r")["t2m"], threshold, options=options)
        direct_gets, direct_bytes = payload_cost(direct_store.trace)
        if (direct_gets, direct_bytes) != (direct.payload_requests, direct.payload_bytes_read):
            raise RuntimeError("storage payload instrumentation and SkipZFP counters disagree")

        # Only the snapshot copy touches the measured store in this path.
        fixed_store = TracedStore(path)
        snapshot = asyncio.run(copy_to_memory(fixed_store, keys))
        fixed = query_gt(zarr.open_group(snapshot, mode="r")["t2m"], threshold, options=options)
        expected = int(np.count_nonzero(decoded > threshold))
        if direct.count != expected or fixed.count != expected:
            raise RuntimeError(f"wrong count at threshold {threshold}: {direct.count=}, {fixed.count=}, {expected=}")
        if fixed.maybe_blocks != direct.maybe_blocks:
            raise RuntimeError(f"fixed snapshot changed the decode plan at threshold {threshold}")

        trace = tuple(fixed_store.trace)
        if tuple(event.key for event in trace) != keys or any(
            event.byte_range is not None or event.received_bytes is None for event in trace
        ):
            raise RuntimeError("each snapshot key must have exactly one complete successful GET")
        if not fixed_trace:
            fixed_trace = trace
        elif trace != fixed_trace:
            raise RuntimeError(f"fixed read trace changed at threshold {threshold}")

        fixed_gets, fixed_bytes = payload_cost(fixed_store.trace)
        rows.append(
            dict(
                threshold=threshold,
                count=expected,
                direct_payload_gets=direct_gets,
                direct_payload_bytes=direct_bytes,
                fixed_payload_gets=fixed_gets,
                fixed_payload_bytes=fixed_bytes,
                fixed_all_gets=len(trace),
                fixed_all_bytes=sum(event.received_bytes or 0 for event in trace),
                client_decoded_blocks=fixed.maybe_blocks,
                total_blocks=fixed.total_blocks,
            )
        )

    return dict(
        rows=rows,
        fixed_trace=[event._asdict() for event in fixed_trace],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="show counts, costs, and the full fixed trace as JSON")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="skipzfp-fixed-read-") as scratch:
        store = Path(scratch) / "synthetic.zarr"
        write(str(store), test_data(), (1, 2, 0))
        result = evaluate(store)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("    T      COUNT  direct I/O             fixed I/O              client decoded blocks")
        for row in result["rows"]:
            print(
                f"{row['threshold']:5g} {row['count']:10,}  "
                f"{row['direct_payload_gets']:3} GETs {row['direct_payload_bytes']:9,} B  "
                f"{row['fixed_payload_gets']:3} GETs {row['fixed_payload_bytes']:9,} B  "
                f"{row['client_decoded_blocks']:7,}/{row['total_blocks']:,}"
            )
        print("I/O columns show payload only. All counts match a full scan of the decoded array.")
        print("The complete ordered GET trace, including metadata, is identical for every threshold.")


if __name__ == "__main__":
    main()
