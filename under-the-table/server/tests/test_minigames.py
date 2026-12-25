import random

import pytest

import config
from engine.cases import contains_keyword, load_case
from engine.minigames import Cipher, Safe, cipher_text, hint_text, new_minigame, score

CASES = sorted(p.stem for p in config.CASES_DIR.glob("case_???.json"))


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


@pytest.mark.parametrize("case_id", CASES)
def test_hints_are_short_enough_to_decode_and_hide_the_keywords(case_id):
    case = load_case(case_id)
    texts = [cipher_text(case, level) for level in (1, 2, 3)]
    assert len(set(texts)) == 3
    for text in texts:
        assert 0 < len(text.replace(" ", "")) <= config.MAX_HINT_SYLLABLES
        assert not contains_keyword(case, text)


def test_third_hint_spells_the_initials():
    assert hint_text(load_case("case_000"), 3) == "초성은 ㄴ ㅅ(니은 시옷)"
    assert hint_text(load_case("case_001"), 3) == "초성은 ㅂ ㅁ ㅈ(비읍 미음 지읒)"


@pytest.mark.parametrize("seed", range(20))
def test_the_cipher_never_shows_the_initials_it_hides(seed):
    game = Cipher(cipher_text(load_case("case_001"), 3), random.Random(seed), Clock())
    assert "ㅂ ㅁ ㅈ" not in str(game.view()) and "비읍" not in game.view()["cipher"]
    assert game.submit("초성은 비읍 미음 지읒")["status"] == "won"


@pytest.mark.parametrize("seed", range(40))
def test_a_player_can_decode_the_cipher_from_what_is_shown(seed):
    text = "쌍둥이 형이 빵을 훔쳤다"
    game = Cipher(text, random.Random(seed), Clock())
    view = game.view()
    assert text not in str(view) and view["cipher"] != text
    if view["method"] == "shift":
        order, key = view["order"], view["key"]
        back = {c: order[(i - key) % len(order)] for i, c in enumerate(order)}
    else:
        back = view["table"]
    assert decode(view, back) == text
    assert game.submit(text)["status"] == "won"


def decode(view, back):
    """Written from the player's side: swap each first consonant using only the shown clue."""
    leads = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
    words = []
    for word in view["cipher"].split(" "):
        out = ""
        if view["method"] == "shift":
            for ch in word:
                code = ord(ch) - 0xAC00
                lead = back.get(leads[code // 588], leads[code // 588])
                out += chr(0xAC00 + leads.index(lead) * 588 + code % 588)
        else:
            for part in word.split("·"):
                digits = "".join(c for c in part if c.isdigit())
                rest = ord(part[len(digits):]) - 0xAC00  # the rest of the syllable is shown on a silent ㅇ
                out += chr(0xAC00 + leads.index(back[int(digits)]) * 588 + rest % 588)
        words.append(out)
    return " ".join(words)


def test_cipher_accepts_spacing_and_punctuation_differences():
    assert Cipher("우산은 무엇을 막나요", random.Random(1), Clock()).submit(" 우산은무엇을 막나요? ")["status"] == "won"


def test_cipher_allows_one_answer_only():
    game = Cipher("우산은 무엇을 막나요", random.Random(1), Clock())
    assert game.submit("우산은 무엇을 먹나요")["status"] == "lost"
    with pytest.raises(ValueError):
        game.submit("우산은 무엇을 막나요")


@pytest.mark.parametrize("secret,guess,expected", [
    ("123", "123", (3, 0)), ("123", "231", (0, 3)), ("123", "145", (1, 0)), ("123", "415", (0, 1)),
    ("012", "210", (1, 2)), ("123", "456", (0, 0)),
])
def test_score(secret, guess, expected):
    assert score(secret, guess) == expected


def test_safe_secret_is_three_different_digits_and_never_shown():
    secrets = set()
    for seed in range(200):
        game = Safe(random.Random(seed), Clock())
        assert len(game.secret) == 3 and len(set(game.secret)) == 3 and game.secret.isdecimal()
        assert game.secret not in str(game.view())
        secrets.add(game.secret)
    assert len(secrets) > 100


def test_safe_gives_feedback_until_the_tries_run_out():
    game = Safe(random.Random(1), Clock())
    game.secret = "123"
    result = game.submit("132")
    assert result == {"status": "playing", "strikes": 1, "balls": 2, "left": config.SAFE_TRIES - 1}
    for _ in range(config.SAFE_TRIES - 1):
        result = game.submit("456")
    assert result["status"] == "lost"
    assert "123" not in str(result) + str(game.view())
    with pytest.raises(ValueError):
        game.submit("123")


def test_safe_opens():
    game = Safe(random.Random(1), Clock())
    assert game.submit(f" {game.secret} ")["status"] == "won"


@pytest.mark.parametrize("bad", ["", "12", "1234", "112", "abc", "１２３", "-12"])
def test_a_mistyped_guess_does_not_use_up_a_try(bad):
    game = Safe(random.Random(1), Clock())
    with pytest.raises(ValueError):
        game.submit(bad)
    assert game.view()["left"] == config.SAFE_TRIES


@pytest.mark.parametrize("late,status", [(0, "won"), (0.01, "lost")])
def test_time_limit(late, status):
    clock = Clock()
    games = [Safe(random.Random(1), clock), Cipher("우산은 무엇을 막나요", random.Random(1), clock)]
    answers = [games[0].secret, "우산은 무엇을 막나요"]
    clock.t += config.MINIGAME_SECONDS + late
    assert [g.submit(a)["status"] for g, a in zip(games, answers)] == [status] * 2


def test_time_runs_out_without_an_answer():
    clock = Clock()
    game = Safe(random.Random(1), clock)
    clock.t += config.MINIGAME_SECONDS + 1
    assert game.view()["status"] == "lost" and game.view()["seconds_left"] == 0


def test_new_minigame_picks_both_kinds():
    case = load_case("case_001")
    kinds = {new_minigame(case, 1, random.Random(s)).view()["kind"] for s in range(30)}
    assert kinds == {"cipher", "safe"}


def test_cipher_uses_the_hint_being_unlocked():
    case = load_case("case_001")
    games = [new_minigame(case, 2, random.Random(s)) for s in range(30)]
    cipher = next(g for g in games if isinstance(g, Cipher))
    assert cipher.submit(hint_text(case, 2))["status"] == "won"
