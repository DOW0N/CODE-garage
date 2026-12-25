from tools.share import ADDRESS, saved


def test_only_the_game_address_is_shown():
    assert ADDRESS.search("INF |  https://calm-red-fox.trycloudflare.com   |")[0] == "https://calm-red-fox.trycloudflare.com"
    assert not ADDRESS.search('failed: Post "https://api.trycloudflare.com/tunnel": EOF')


def test_answers_are_asked_only_once(tmp_path):
    path = tmp_path / "data" / "key.txt"
    assert saved(path, lambda: " abc \n") == "abc"
    assert saved(path, lambda: 1 / 0) == "abc"
