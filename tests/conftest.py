"""Lets every test import ospice and its neighbours, whichever file pytest loads first."""
import pathlib
import sys

for d in (pathlib.Path(__file__).parent, pathlib.Path(__file__).parent.parent):
    sys.path.insert(0, str(d))
