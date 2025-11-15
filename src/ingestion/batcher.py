"""Batching utilities."""

from typing import Iterable, List, TypeVar, Generator

T = TypeVar('T')


def batch(iterable: Iterable[T], size: int) -> Generator[List[T], None, None]:
    """Efficiently batch an iterable into chunks of given size.

    Args:
        iterable: Items to batch
        size: Batch size

    Yields:
        Batches of items

    Example:
        >>> for b in batch(range(10), 3):
        ...     print(b)
        [0, 1, 2]
        [3, 4, 5]
        [6, 7, 8]
        [9]
    """
    batch_list: List[T] = []
    for item in iterable:
        batch_list.append(item)
        if len(batch_list) >= size:
            yield batch_list
            batch_list = []
    if batch_list:
        yield batch_list
