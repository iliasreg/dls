"""Name search over the whole tree. Walking opens every group, so it is cached per file."""
from __future__ import annotations

from .readers import Node


def walk(node: Node, path: tuple[Node, ...] = ()):
    """Yield (path, node) for every descendant; path starts at the root and ends at the node."""
    for c in node.children:
        p = path + (c,)
        yield p, c
        if c.is_group:
            yield from walk(c, p)


def find(root: Node, query: str, variables_only: bool = False) -> list[tuple[Node, ...]]:
    q = query.lower()
    if not q:
        return []
    return [
        p for p, n in walk(root) if q in n.name.lower() and not (variables_only and n.is_group)
    ]
