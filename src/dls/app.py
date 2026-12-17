from __future__ import annotations

from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import Footer, Header, Static, Tree

from .readers import Node


def describe(node: Node) -> str:
    lines = [f"{node.kind}: {node.name}"]
    lines += [f"  {k}: {v}" for k, v in node.info.items()]
    if node.attrs:
        lines.append("attributes:")
        lines += [f"  {k} = {v}" for k, v in node.attrs.items()]
    if node.kind != "group":
        try:
            lines += ["preview:", node.get_preview()]
        except Exception as e:  # unreadable data should not crash the UI
            lines.append(f"preview failed: {e}")
    return "\n".join(lines)


class DlsApp(App):
    BINDINGS = [("q", "quit", "Quit")]
    CSS = "Tree { width: 40%; } #detail { width: 60%; padding: 0 1; overflow: auto; }"

    def __init__(self, root: Node):
        super().__init__()
        self.root_node = root

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            yield Tree(self.root_node.name, data=self.root_node, id="tree")
            yield Static("", id="detail", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        tree = self.query_one(Tree)
        self._fill(tree.root, self.root_node)
        tree.root.expand()
        self.title = f"dls {self.root_node.name}"

    def _fill(self, tnode, node: Node) -> None:
        for c in node.children:
            if c.children or c.kind == "group":
                self._fill(tnode.add(c.name, data=c), c)
            else:
                tnode.add_leaf(f"{c.name}  {c.info.get('dtype', '')} {c.info.get('shape', '')}", data=c)

    def on_tree_node_highlighted(self, event: Tree.NodeHighlighted) -> None:
        if event.node.data is not None:
            self.query_one("#detail", Static).update(describe(event.node.data))
