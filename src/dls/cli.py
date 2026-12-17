import argparse
import sys

from . import __version__
from .readers import read


def main() -> None:
    p = argparse.ArgumentParser(prog="dls", description="Browse scientific data files.")
    p.add_argument("--version", action="version", version=f"dls {__version__}")
    p.add_argument("file")
    args = p.parse_args()
    try:
        root = read(args.file)
    except Exception as e:
        sys.exit(f"dls: {e}")
    from .app import DlsApp

    DlsApp(root, args.file).run()
