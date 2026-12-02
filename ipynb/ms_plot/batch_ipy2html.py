#!/usr/bin/env python3
"""
Batch-convert notebooks to HTML with ipy2html.convert (default style).

Usage:
    python batch_ipy2html.py notes/ other/a.ipynb more/b.ipynb
    python batch_ipy2html.py notes/ -r             # also search subfolders
    python batch_ipy2html.py notes/ x.ipynb -o html/   # all output in html/

Each argument can be a directory (its .ipynb files are converted) or a
notebook. By default each HTML file is written next to its notebook.
Keep this file in the same folder as ipy2html.py.
"""

import argparse
import sys
from pathlib import Path

from ipy2html import convert


def find_notebooks(paths, recursive=False):
    found = []
    for p in map(Path, paths):
        if p.is_dir():
            hits = p.rglob("*.ipynb") if recursive else p.glob("*.ipynb")
            found += sorted(h for h in hits
                            if ".ipynb_checkpoints" not in h.parts)
        elif p.suffix == ".ipynb" and p.is_file():
            found.append(p)
        else:
            print(f"Skipping (not a notebook or folder): {p}", file=sys.stderr)
    return list(dict.fromkeys(found))  # drop duplicates, keep order


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("paths", nargs="+", help="Folders and/or .ipynb files")
    parser.add_argument("-o", "--output-dir",
                        help="Put all HTML here (default: next to each notebook)")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="Also convert notebooks in subfolders")
    args = parser.parse_args()

    notebooks = find_notebooks(args.paths, args.recursive)
    failed = []
    for nb in notebooks:
        try:
            convert(str(nb), args.output_dir or str(nb.parent))
        except Exception as err:
            print(f"FAILED {nb}: {err}", file=sys.stderr)
            failed.append(nb)

    print(f"\n{len(notebooks) - len(failed)}/{len(notebooks)} converted.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
