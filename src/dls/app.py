from __future__ import annotations

from pathlib import Path

from rich.text import Text
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Footer, Header, Input, OptionList, Static, Tree
from textual.widgets.option_list import Option
from textual.worker import get_current_worker

from .files import count_nodes, human, metadata, siblings, summary
from .filtering import parse as parse_filter
from .nav import NAV_BINDINGS, NavMixin
from .readers import Node, read
from .search import find
from .stats import compute, format_table
from .view import MAX_MATCHES, ArrayView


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


class FolderScreen(NavMixin, ModalScreen):
    """Supported files in the opened file's folder. enter opens one, ctrl+s closes."""

    BINDINGS = [
        ("ctrl+s", "dismiss", "Close"),
        Binding("escape", "dismiss", "Close", show=False),
        *NAV_BINDINGS,
    ]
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


class MetadataScreen(NavMixin, Screen):
    """File metadata on its own screen: scroll with the usual keys, ctrl+f to search the text."""

    BINDINGS = [
        Binding("escape", "back", "Close"),
        Binding("m", "back", "Close", priority=True),
        Binding("ctrl+f", "search", "Search", priority=True),
        *NAV_BINDINGS,
    ]
    CSS = """
    #mscroll { height: 1fr; padding: 0 1; }
    #msearch { display: none; dock: bottom; }
    #msearch.open { display: block; }
    """

    def __init__(self, text: Text):
        super().__init__()
        self.base = text
        self._matches: list[int] = []  # character offsets into the plain text
        self._i = 0
        self._searching = False

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="mscroll"):
            yield Static(self.base, id="mtext", markup=False)
        yield Input(id="msearch", placeholder="Search metadata (enter: next match)")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#mscroll").focus()
        self.sub_title = "metadata"

    def check_action(self, action: str, parameters) -> bool | None:
        if action == "search":
            return not self._searching
        return True

    def action_search(self) -> None:
        self._searching = True
        box = self.query_one("#msearch", Input)
        box.value = ""
        box.add_class("open")
        box.focus()
        self.refresh_bindings()

    def action_back(self) -> None:
        if self._searching:
            self._searching = False
            self.query_one("#msearch", Input).remove_class("open")
            self.query_one("#mscroll").focus()
            self.query_one("#mtext", Static).update(self.base)
            self.sub_title = "metadata"
            self.refresh_bindings()
        else:
            self.dismiss()

    def on_input_changed(self, event: Input.Changed) -> None:
        q = event.value.lower()
        plain = self.base.plain.lower()
        self._matches = []
        i = plain.find(q) if q else -1
        while i != -1:
            self._matches.append(i)
            i = plain.find(q, i + len(q))
        self._i = 0
        self._show_match(len(q))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if self._matches:
            self._i = (self._i + 1) % len(self._matches)
            self._show_match(len(event.value))

    def _show_match(self, n: int) -> None:
        shown = self.base.copy()
        for k, start in enumerate(self._matches):
            shown.stylize("black on yellow" if k != self._i else "bold black on orange1", start, start + n)
        self.query_one("#mtext", Static).update(shown)
        if not self._matches:
            self.sub_title = "no match" if n else "metadata"
            return
        self.sub_title = f"match {self._i + 1}/{len(self._matches)}"
        self._scroll_to(self._matches[self._i])

    def _scroll_to(self, offset: int) -> None:
        """Scroll so the line holding `offset` is visible, counting wrapped lines above it."""
        width = max(self.query_one("#mtext", Static).size.width, 20)
        row = self.base.plain.count("\n", 0, offset)
        above = self.base.plain.split("\n")[:row]
        y = sum(max(1, len(Text(ln).wrap(self.app.console, width))) for ln in above)
        self.query_one("#mscroll").scroll_to(y=max(0, y - 3), animate=False)


class DataScreen(NavMixin, Screen):
    """Table view of one variable.

    Leading dimensions of N-D data are stepped with [ and ]; / filters rows, g and c jump."""

    BINDINGS = [
        Binding("escape", "back", "Close"),
        Binding("v", "back", "Close"),
        Binding("/", "ask('filter')", "Filter"),
        Binding("x", "clear_filter", "Clear filter"),
        Binding("g", "ask('row')", "Go to row"),
        Binding("c", "ask('col')", "Go to column"),
        Binding("[", "step(-1)", "Prev slice"),
        Binding("]", "step(1)", "Next slice"),
        Binding("d", "cycle", "Switch dim"),
        *NAV_BINDINGS,
    ]
    CSS = """
    #dtitle { height: 1; padding: 0 1; }
    #dinput { display: none; dock: bottom; }
    #dinput.open { display: block; }
    """
    PROMPTS = {
        "filter": "Filter rows: column > 5 and name contains abc (empty: clear)",
        "row": "Go to row number",
        "col": "Go to column name or number",
    }

    def __init__(self, node: Node):
        super().__init__()
        self.node = node
        self._mode = ""
        self._progress: float | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="dtitle", markup=False)
        yield ArrayView(self.node.array_fn(), self.node.info.get("dims"))
        yield Input(id="dinput")
        yield Footer()

    def on_mount(self) -> None:
        self.sub_title = self.node.name
        self.query_one(ArrayView).focus()
        self._title()

    def _title(self) -> None:
        view = self.query_one(ArrayView)
        dtype = self.node.info.get("dtype", "")
        text = f"{self.node.name}  {dtype}  {view.slice_label()}"
        if view.rows is not None:
            text += f"   |   {view.shown:,} of {view.nrows:,} rows: {view.filter_text}"
        if self._progress is not None:
            text += f"   scanning {self._progress:.0%} (esc cancels)"
        self.query_one("#dtitle", Static).update(text)

    def check_action(self, action: str, parameters) -> bool | None:
        if self._mode:  # while typing, the footer offers only esc
            return action == "back"
        view = self.query_one(ArrayView)
        if action in {"step", "cycle"}:
            if not view.lead or (action == "cycle" and len(view.lead) < 2):
                return False
        if action == "clear_filter":
            return view.rows is not None
        return True

    def action_back(self) -> None:
        if self._mode:
            self._close_input()
        elif self._progress is not None:
            self.workers.cancel_group(self, "filter")
            self._progress = None
            self._title()
        else:
            self.dismiss()

    def action_ask(self, mode: str) -> None:
        self._mode = mode
        box = self.query_one("#dinput", Input)
        box.placeholder = self.PROMPTS[mode]
        box.value = self.query_one(ArrayView).filter_text if mode == "filter" else ""
        box.add_class("open")
        box.focus()
        self.refresh_bindings()

    def _close_input(self) -> None:
        self._mode = ""
        self.query_one("#dinput", Input).remove_class("open")
        self.query_one(ArrayView).focus()
        self.refresh_bindings()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        mode, text, view = self._mode, event.value.strip(), self.query_one(ArrayView)
        self._close_input()
        try:
            if mode == "filter":
                self._apply_filter(text)
            elif mode == "row":
                shown = view.jump_row(int(text))
                self.notify(f"row {shown}")
            elif mode == "col":
                self.notify(f"column {view.jump_col(text)}")
        except ValueError as e:
            self.notify(str(e), severity="error")

    def _apply_filter(self, text: str) -> None:
        view = self.query_one(ArrayView)
        self.workers.cancel_group(self, "filter")
        self._progress = None
        if not text:
            view.set_rows(None, "")
            self._title()
            return
        conds = parse_filter(text, view.col_names, view.ncols)
        self._progress = 0.0
        self._title()
        self.run_worker(lambda: self._scan(view, conds, text), thread=True, group="filter")

    def _scan(self, view: ArrayView, conds, text: str) -> None:
        worker = get_current_worker()

        def progress(frac: float) -> None:
            self._progress = frac
            self.app.call_from_thread(self._title)

        rows = view.compute_filter(conds, progress, lambda: worker.is_cancelled)
        if rows is not None:
            self.app.call_from_thread(self._finish_filter, view, rows, text)

    def _finish_filter(self, view: ArrayView, rows, text: str) -> None:
        self._progress = None
        view.set_rows(rows, text)
        self._title()
        self.refresh_bindings()
        if len(rows) >= MAX_MATCHES:
            self.notify(f"showing the first {MAX_MATCHES:,} matches", severity="warning")

    def action_clear_filter(self) -> None:
        self.query_one(ArrayView).set_rows(None, "")
        self._title()
        self.refresh_bindings()

    def action_step(self, delta: int) -> None:
        self.query_one(ArrayView).step(delta)
        self._title()
        self.refresh_bindings()

    def action_cycle(self) -> None:
        self.query_one(ArrayView).cycle()
        self._title()


class DlsApp(NavMixin, App):
    BINDINGS = [
        ("q", "quit", "Quit"),
        ("s", "stats", "Stats"),
        ("ctrl+s", "folder", "Folder files"),
        ("f", "find", "Find variable"),
        ("m", "metadata", "File metadata"),
        ("v", "view", "View data"),
        Binding("escape", "close_find", "Close"),
        Binding("escape", "back_to_tree", "Back to tree"),
        *NAV_BINDINGS,
    ]
    CSS = """
    Tree { width: 40%; }
    #detailbox { width: 60%; padding: 0 1; }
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
        self._counts: dict[int, tuple[int, int]] = {}
        self._hits: list[tuple[Node, ...]] = []
        self._hit_i = 0
        self._search_cache: dict[str, list[tuple[Node, ...]]] = {}

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            yield Tree(self.root_node.name, data=self.root_node, id="tree")
            with VerticalScroll(id="detailbox"):
                yield Static("", id="detail", markup=False)
        yield Input(id="query")
        yield Footer()

    def on_mount(self) -> None:
        tree = self.query_one(Tree)
        tree.auto_expand = False
        self._fill(tree.root)
        tree.root.expand()
        tree.focus()
        self.title = f"dls {self.root_node.name}"

    def get_system_commands(self, screen):
        yield from super().get_system_commands(screen)
        yield SystemCommand("Folder files", "List data files next to the opened one", self.action_folder)
        yield SystemCommand("View data", "Table view of the selected variable", self.action_view)
        yield SystemCommand("File metadata", "Path, size and global attributes", self.action_metadata)
        yield SystemCommand("Find variable", "Jump to a variable by name", self.action_find)
        yield SystemCommand("Stats", "Statistics of the selected variable", self.action_stats)

    def _show(self, text: str) -> None:
        self.query_one("#detail", Static).update(text)
        self.query_one("#detailbox").scroll_home(animate=False)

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
        self.refresh_bindings()
        if self._current is self.root_node:
            self._show_summary()
        elif self._current is not None:
            self._show(describe(self._current))

    def _show_summary(self) -> None:
        root = self.root_node
        self._show(summary(root, self.path, self._counts.get(id(root))))
        if id(root) not in self._counts:
            self.run_worker(lambda: self._count(root), thread=True, group="counts", exclusive=True)

    def _count(self, root: Node) -> None:
        self._counts[id(root)] = count_nodes(root)
        if root is self.root_node and self._current is root:
            self.call_from_thread(self._show_summary)

    def action_stats(self) -> None:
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

    def action_view(self) -> None:
        node = self._current
        if node is None or node.array_fn is None:
            self._show("Select a variable, then press v.")
            return
        if not isinstance(self.screen, DataScreen):
            self.push_screen(DataScreen(node))

    def action_metadata(self) -> None:
        if not isinstance(self.screen, MetadataScreen):
            self.push_screen(MetadataScreen(metadata(self.root_node, self.path)))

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
        self._counts.clear()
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
        if action.startswith("nav"):
            return True
        if isinstance(self.screen, (MetadataScreen, DataScreen)):
            return False  # these screens show only their own keys
        if action == "view":
            node = self._current
            return bool(node and node.array_fn and not self._finding)
        if action == "close_find":
            return self._finding
        if action == "back_to_tree":
            return not self._finding and self.query_one("#detailbox").has_focus
        if self._finding and action in {"quit", "stats", "folder", "find", "metadata", "view"}:
            return False
        return True

    def action_back_to_tree(self) -> None:
        self.query_one(Tree).focus()

    def on_tree_node_selected(self, event: Tree.NodeSelected) -> None:
        # enter on a variable or on the file name moves focus to the detail pane so it can be scrolled;
        # enter on a subgroup toggles it (auto_expand is off, so the tree never toggles by itself)
        node = event.node
        if node.data is None:
            return
        if node.is_root or not node.data.is_group:
            self.query_one("#detailbox").focus()
        else:
            node.toggle()

    def on_tree_node_collapsed(self, event: Tree.NodeCollapsed) -> None:
        if event.node.is_root:  # the file's top level stays open
            event.node.expand()

    def on_descendant_focus(self, event) -> None:
        self.refresh_bindings()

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
