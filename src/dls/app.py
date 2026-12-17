from __future__ import annotations

from pathlib import Path

from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.containers import Horizontal
from textual.screen import ModalScreen
from textual.widgets import Footer, Header, Input, OptionList, Static, Tree
from textual.widgets.option_list import Option

from .files import human, siblings
from .readers import Node, read
from .search import find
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


class FolderScreen(ModalScreen):
    """Supported files in the opened file's folder. enter opens one, ctrl+s closes."""

    BINDINGS = [("ctrl+s", "dismiss", "Close"), Binding("escape", "dismiss", "Close", show=False)]
    CSS = """
    FolderScreen { align: center middle; }
    OptionList { width: 70%; height: 70%; border: round $accent; }
    """

    def __init__(self, current: Path):
        super().__init__()
        self.current = current.resolve()

    def compose(self) -> ComposeResult:
        files = siblings(self.current)
        opts = [
            Option(
                f"{p.name}   {human(p.stat().st_size)}" + ("   (open)" if p == self.current else ""),
                id=str(p),
            )
            for p in files
        ]
        box = OptionList(*opts)
        box.border_title = str(self.current.parent)
        yield box
        yield Footer()

    def on_mount(self) -> None:
        box = self.query_one(OptionList)
        box.focus()
        ids = [o.id for o in box.options]
        if str(self.current) in ids:
            box.highlighted = ids.index(str(self.current))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(Path(event.option.id))


class DlsApp(App):
    BINDINGS = [
        ("q", "quit", "Quit"),
        ("t", "table", "Stats table"),
        ("ctrl+s", "folder", "Folder files"),
        ("f", "find", "Find variable"),
        Binding("escape", "close_find", "Close"),
    ]
    CSS = """
    Tree { width: 40%; }
    #detail { width: 60%; padding: 0 1; overflow: auto; }
    #query { display: none; dock: bottom; }
    #query.open { display: block; }
    """

    def __init__(self, root: Node, path: str | Path | None = None):
        super().__init__()
        self.root_node = root
        self.path = Path(path) if path else None
        self._stats: dict[int, str] = {}
        self._current: Node | None = None
        self._finding = False
        self._hits: list[tuple[Node, ...]] = []
        self._hit_i = 0
        self._search_cache: dict[str, list[tuple[Node, ...]]] = {}

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            yield Tree(self.root_node.name, data=self.root_node, id="tree")
            yield Static("", id="detail", markup=False)
        yield Input(id="query")
        yield Footer()

    def on_mount(self) -> None:
        tree = self.query_one(Tree)
        self._fill(tree.root)
        tree.root.expand()
        tree.focus()
        self.title = f"dls {self.root_node.name}"

    def get_system_commands(self, screen):
        yield from super().get_system_commands(screen)
        yield SystemCommand("Folder files", "List data files next to the opened one", self.action_folder)
        yield SystemCommand("Find variable", "Jump to a variable by name", self.action_find)
        yield SystemCommand("Stats table", "Statistics of the selected variable", self.action_table)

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

    # --- folder browser --------------------------------------------------

    def action_folder(self) -> None:
        if self.path is None:
            self._show("No file path known.")
            return
        self.push_screen(FolderScreen(self.path), self._open_chosen)

    def _open_chosen(self, chosen: Path | None) -> None:
        if chosen is None or chosen.resolve() == self.path.resolve():
            return
        try:
            root = read(chosen)
        except Exception as e:
            self._show(f"cannot open {chosen.name}: {e}")
            return
        self.root_node, self.path = root, chosen
        self._stats.clear()
        self._search_cache.clear()
        self._hits = []
        self._current = None
        tree = self.query_one(Tree)
        tree.clear()
        tree.root.set_label(root.name)
        tree.root.data = root
        self._fill(tree.root)
        tree.root.expand()
        tree.focus()
        self.title = f"dls {root.name}"
        self._show("")

    # --- find ------------------------------------------------------------

    def action_find(self) -> None:
        self._finding = True
        box = self.query_one("#query", Input)
        box.placeholder = "Find variable (enter: next match, empty + enter: close)"
        box.value = ""
        box.add_class("open")
        box.focus()
        self.refresh_bindings()

    def check_action(self, action: str, parameters) -> bool | None:
        # while the find box is open the footer offers only esc
        if action == "close_find":
            return self._finding
        if self._finding and action in {"quit", "table", "folder", "find"}:
            return False
        return True

    def action_close_find(self) -> None:
        if self._finding:
            self._close_find()

    def _close_find(self) -> None:
        self._finding = False
        self.sub_title = ""
        self.query_one("#query", Input).remove_class("open")
        self.query_one(Tree).focus()
        self.refresh_bindings()

    def on_input_changed(self, event: Input.Changed) -> None:
        if not self._finding:
            return
        q = event.value.lower()
        if q not in self._search_cache:
            self._search_cache[q] = find(self.root_node, q, variables_only=True)
        self._hits, self._hit_i = self._search_cache[q], 0
        self._goto_hit()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if not event.value:
            self._close_find()
        elif self._hits:
            self._hit_i = (self._hit_i + 1) % len(self._hits)
            self._goto_hit()

    def on_descendant_blur(self, event) -> None:
        # tab or a click on the tree leaves the box
        if self._finding and isinstance(event.widget, Input):
            self._close_find()

    def _goto_hit(self) -> None:
        if not self._hits:
            self.sub_title = "no match" if self.query_one("#query", Input).value else ""
            return
        path = self._hits[self._hit_i]
        self.sub_title = f"match {self._hit_i + 1}/{len(self._hits)}"
        tree = self.query_one(Tree)
        tnode = tree.root
        for node in path:
            self._fill(tnode)
            tnode.expand()
            tnode = next(c for c in tnode.children if c.data is node)
        tree.move_cursor(tnode)
