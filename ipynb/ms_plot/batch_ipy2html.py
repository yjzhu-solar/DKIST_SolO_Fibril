#!/usr/bin/env python3
"""
Convert notebooks to HTML for the DKIST_SolO_Fibril GitHub Pages site:
ipy2html.convert (default style), then fix_links on the new pages.

Usage (from ipynb/ms_plot/):
    python batch_ipy2html.py .                                   # this folder
    python batch_ipy2html.py . ../trace_fibril/bg_removal_test.ipynb
    python batch_ipy2html.py ../extrapolation -r                 # + subfolders

Each argument can be a folder (its .ipynb files) or a notebook.
"""

import argparse
import sys
from pathlib import Path

from fix_links import process_file
from ipy2html import convert

# This script sits in <repo>/ipynb/ms_plot/; the site pages in <repo>/ipynb_html/
HTML_DIR = Path(__file__).resolve().parents[2] / "ipynb_html"
SITE_URL = "https://yjzhu-solar.github.io/DKIST_SolO_Fibril"
SITE_PREFIX = "ipynb_html"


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
    return list(dict.fromkeys(p.resolve() for p in found))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("paths", nargs="+", help="Folders and/or .ipynb files")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="Also convert notebooks in subfolders")
    parser.add_argument("-o", "--output-dir", default=HTML_DIR, type=Path,
                        help=f"Where to write the HTML (default: {HTML_DIR})")
    args = parser.parse_args()

    if not args.output_dir.is_dir():
        sys.exit(f"Output folder not found: {args.output_dir}")

    notebooks = find_notebooks(args.paths, args.recursive)

    # All pages go into one folder, so two notebooks with the same name
    # would overwrite each other's page.
    by_name = {}
    for nb in notebooks:
        by_name.setdefault(nb.stem, []).append(nb)
    clashes = {k: v for k, v in by_name.items() if len(v) > 1}
    if clashes:
        for name, nbs in clashes.items():
            print(f"Same name, would overwrite {name}.html:", file=sys.stderr)
            for nb in nbs:
                print(f"    {nb}", file=sys.stderr)
        sys.exit("Pass only one of each and run again.")

    failed = []
    for nb in notebooks:
        try:
            convert(str(nb), str(args.output_dir))
            process_file(args.output_dir / f"{nb.stem}.html",
                         SITE_URL, SITE_PREFIX)
        except Exception as err:
            print(f"FAILED {nb}: {err}", file=sys.stderr)
            failed.append(nb)

    print(f"\n{len(notebooks) - len(failed)}/{len(notebooks)} converted "
          f"into {args.output_dir}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
