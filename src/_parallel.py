"""Bounded parallel work that preserves manifest order."""

from collections import deque
from concurrent.futures import Executor


def ordered_map(pool: Executor, function, values, *, limit: int):
    pending = deque()
    try:
        for value in values:
            pending.append(pool.submit(function, value))
            if len(pending) >= limit:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for task in pending:
            task.cancel()
