"""Lets every test import ospice and its neighbours, whichever file pytest loads first."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
for d in (pathlib.Path(__file__).resolve().parent, ROOT / "src", ROOT):
    sys.path.insert(0, str(d))
