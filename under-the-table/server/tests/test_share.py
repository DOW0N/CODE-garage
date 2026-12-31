import httpx
import pytest

from tools.share import ADDRESS, gemini_key, key_works, saved


def test_only_the_game_address_is_shown():
    assert ADDRESS.search("INF |  https://calm-red-fox.trycloudflare.com   |")[0] == "https://calm-red-fox.trycloudflare.com"
    assert not ADDRESS.search('failed: Post "https://api.trycloudflare.com/tunnel": EOF')


def test_answers_are_asked_only_once(tmp_path):
    path = tmp_path / "data" / "key.txt"
    assert saved(path, lambda: " abc \n") == "abc"
    assert saved(path, lambda: 1 / 0) == "abc"


def test_a_wrong_key_is_asked_again_and_only_a_working_one_is_kept(tmp_path):
    path, typed = tmp_path / "data" / "key.txt", iter(["wrong", " right \n"])
    assert gemini_key(path, lambda: next(typed), lambda k: k == "right") == "right"
    assert gemini_key(path, lambda: 1 / 0, lambda k: k == "right") == "right"
    assert gemini_key(path, lambda: "new", lambda k: k == "new") == "new"  # a saved key that stopped working


def test_skipping_the_key_asks_again_next_time(tmp_path):
    path = tmp_path / "key.txt"
    path.write_text("")  # left by an older version
    assert gemini_key(path, lambda: "", lambda k: True) == ""
    assert gemini_key(path, lambda: "abc", lambda k: True) == "abc"


@pytest.mark.parametrize("status, works", [(200, True), (400, False), (401, False), (403, False), (429, True), (503, True)])
def test_only_a_refused_key_is_wrong(monkeypatch, status, works):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(status))
    assert key_works("abc") is works


def test_no_internet_is_not_a_wrong_key_but_korean_text_is(monkeypatch):
    def down(*a, **k):
        raise httpx.ConnectError("down")
    assert key_works("키") is False
    monkeypatch.setattr(httpx, "get", down)
    assert key_works("abc") is True
