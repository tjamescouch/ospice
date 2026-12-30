"""The page itself: what a deck from a share link can put on it."""
import pytest

import chrome


def test_names_from_a_link_are_text():
    if not chrome.find():
        pytest.skip("no Chrome")
    places = chrome.run({}, page="names.html")["places"]
    bad = {k: v for k, v in places.items() if v is not True}
    assert places and not bad, bad
