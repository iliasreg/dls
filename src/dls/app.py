from __future__ import annotations

from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import Footer, Header, Static, Tree

from .readers import Node
from .stats import compute, format_table


def describe(node: Node) -> str:
    lines = [f"{node.kind}: {node.name}"]
    lines += [f"  {k}: {v}" for k, v in node.info.items()]
    if node.attrs:
        lines.append("attributes:")
        lines += [f"  {k} = {v}" for k, v in node.attrs.items()]
    if not node.is_group:
        try:
            lines += ["preview:", node.get_preview()]
        except Exception as e:  # unreadable data should not crash the UI
            lines.append(f"preview failed: {e}")
    return "\n".join(lines)


class DlsApp(App):
    BINDINGS = [("q", "quit", "Quit"), ("t", "table", "Stats table")]
    CSS = "Tree { width: 40%; } #detail { width: 60%; padding: 0 1; overflow: auto; }"

    def __init__(self, root: Node):
        super().__init__()
        self.root_node = root
        self._stats: dict[int, str] = {}
        self._current: Node | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            yield Tree(self.root_node.name, data=self.root_node, id="tree")
            yield Static("", id="detail", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        tree = self.query_one(Tree)
        self._fill(tree.root)
        tree.root.expand()
        self.title = f"dls {self.root_node.name}"

    def _show(self, text: str) -> None:
        self.query_one("#detail", Static).update(text)

    def _fill(self, tnode) -> None:
        """Add children of a group node once, when it is first opened."""
        if tnode.children:
            return
        for c in tnode.data.children:
            if c.is_group:
                tnode.add(c.name, data=c)
            else:
                tnode.add_leaf(f"{c.name}  {c.info.get('dtype', '')} {c.info.get('shape', '')}", data=c)

    def on_tree_node_expanded(self, event: Tree.NodeExpanded) -> None:
        self._fill(event.node)

    def on_tree_node_highlighted(self, event: Tree.NodeHighlighted) -> None:
        self._current = event.node.data
        if self._current is not None:
            self._show(describe(self._current))

    def action_table(self) -> None:
        node = self._current
        if node is None or node.is_group:
            self._show("Select a variable, then press t.")
            return
        if id(node) in self._stats:
            self._show(f"stats: {node.name}\n\n{self._stats[id(node)]}")
            return
        self._show(f"stats: {node.name}\n\ncomputing...")
        self.run_worker(lambda: self._compute(node), thread=True, exclusive=True)

    def _compute(self, node: Node) -> None:
        try:
            text = format_table(compute(node))
            self._stats[id(node)] = text
        except Exception as e:
            text = f"stats unavailable: {e}"
        if node is self._current:  # user may have moved on
            self.call_from_thread(self._show, f"stats: {node.name}\n\n{text}")
