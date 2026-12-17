"""Nano-style fast navigation, applied to whichever widget has focus."""
from textual.binding import Binding

NAV_BINDINGS = [
    Binding(key, action, show=False)
    for keys, action in (
        (("ctrl+y", "ctrl+up"), "nav('page_up')"),
        (("ctrl+v", "ctrl+down"), "nav('page_down')"),
        (("ctrl+home", "alt+backslash"), "nav('top')"),
        (("ctrl+end", "alt+slash"), "nav('bottom')"),
    )
    for key in keys
]

# per focused widget: first method that exists wins
_METHODS = {
    "page_up": ("action_page_up",),
    "page_down": ("action_page_down",),
    "top": ("action_scroll_home", "action_first"),
    "bottom": ("action_scroll_end", "action_last"),
}


class NavMixin:
    def action_nav(self, where: str) -> None:
        w = self.focused
        for name in _METHODS[where]:
            if w is not None and hasattr(w, name):
                getattr(w, name)()
                return
