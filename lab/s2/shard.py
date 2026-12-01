"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence
    # Problem 2 (skew): keying by depot sends every parcel of a big depot to ONE worker.
    # The full id is unique per parcel, so load spreads evenly across workers.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # Problem 1 (lost/duplicated parcels): built-in hash() of str is salted per process
    # (PYTHONHASHSEED), so two spawned workers disagree on the owner of a key.
    # A content hash gives the same answer in every process.
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % n
