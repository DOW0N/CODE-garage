import pytest

import config

from engine.llm import LLMUnavailable

RIGHT, WRONG = True, False


def pick(game, options, correct):
    texts = {o["text"]: o["correct"] for o in game.case["truth_options"]}
    return next(i for i, text in enumerate(options) if texts[text] is correct)


@pytest.mark.parametrize("words,option,verdict,penalty", [
    (["불면증", "잠"], RIGHT, "정답", 0),
    ([" 수면 ", "불면증 "], RIGHT, "정답", 0),
    (["수면장애", "잠"], RIGHT, "정답", 0),
    (["불면증", "불면"], RIGHT, "키워드 부족", 5),
    (["수면장애", "수면장애"], RIGHT, "키워드 부족", 5),
    (["불면증", ""], RIGHT, "키워드 부족", 5),
    (["불면증"], RIGHT, "키워드 부족", 5),
    (["수면장애", "피아노"], RIGHT, "키워드 부족", 5),
    (["불면증", "잠"], WRONG, "오답", 5),
])
def test_mode_b(setup, words, option, verdict, penalty):
    game, _, _ = setup(llm_up=False)
    options = game.lock_keywords(words)
    result = game.submit_option(pick(game, options, option))
    assert (result.verdict, result.penalty, result.mode) == (verdict, penalty, "B")


def test_options_are_plain_text_and_shuffled(setup):
    game, _, _ = setup(llm_up=False)
    orders = set()
    for _ in range(30):
        game, _, _ = setup(llm_up=False)
        options = game.lock_keywords(["a", "b"])
        assert sorted(options) == sorted(o["text"] for o in game.case["truth_options"])
        orders.add(tuple(options))
        game.submit_option(pick(game, options, WRONG))
    assert len(orders) > 1


def test_no_way_back_after_the_options_are_shown(setup):
    game, _, _ = setup(llm_up=False)
    with pytest.raises(ValueError):
        game.submit_option(0)
    game.lock_keywords(["불면증", "잠"])
    for action in (lambda: game.ask("문이 열렸나요?"), lambda: game.submit_text("모두 잤다"),
                   lambda: game.lock_keywords(["불면증", "잠"]), lambda: game.submit_option(4),
                   lambda: game.submit_option(-1), lambda: game.choose(None)):
        with pytest.raises(ValueError):
            action()


@pytest.mark.parametrize("words", [["a", "b", "c"], ["가" * 16, "잠"]])
def test_keyword_boxes_are_limited(setup, words):
    game, _, _ = setup(llm_up=False)
    with pytest.raises(ValueError):
        game.lock_keywords(words)


@pytest.mark.parametrize("text,reply,verdict,penalty", [
    ("불면증 환자가 모두 잠들었다", ("정답", True, []), "정답", 0),
    ("모두 잠들었다", ("키워드 부족", True, [0]), "키워드 부족", 5),
    ("모두 잠들었다", ("정답", True, [0]), "키워드 부족", 5),
    ("불면증 환자가 모두 잠들었다", ("키워드 부족", True, [0, 1]), "정답", 0),
    ("수면장애 환자를 위한 연주회였다", ("키워드 부족", True, [1]), "키워드 부족", 5),
    ("불면증 환자가 화가 났다", ("키워드 부족", False, [1]), "오답", 5),
    ("불면증 환자가 모두 잠들었고 불이 났다", ("오답", True, []), "오답", 5),
])
def test_mode_a(setup, text, reply, verdict, penalty):
    game, llm, _ = setup()
    llm.reply = dict(zip(("verdict", "chain_ok", "missing_keywords"), reply))
    result = game.submit_text(text)
    assert (result.verdict, result.penalty, result.mode) == (verdict, penalty, "A")


def test_mode_a_falls_back_for_one_submission_only(setup):
    game, llm, _ = setup()
    with pytest.raises(ValueError):
        game.lock_keywords(["불면증", "잠"])
    llm.fail = True
    with pytest.raises(LLMUnavailable):
        game.submit_text("모두 잠들었다")
    options = game.lock_keywords(["불면증", "잠"])
    assert game.submit_option(pick(game, options, WRONG)).mode == "B"
    assert game.mode == "A"
    with pytest.raises(ValueError):
        game.lock_keywords(["불면증", "잠"])


def test_fallback_ends_when_the_player_goes_back_to_asking(setup):
    game, llm, _ = setup()
    llm.fail = True
    with pytest.raises(LLMUnavailable):
        game.submit_text("모두 잠들었다")
    game.ask("바다가 정말 넓었나요?")
    with pytest.raises(ValueError):
        game.lock_keywords(["불면증", "잠"])


@pytest.mark.parametrize("text", ["", "  ", "가" * 501])
def test_mode_a_rejects_empty_and_huge_text(setup, text):
    game, llm, _ = setup()
    with pytest.raises(ValueError):
        game.submit_text(text)
    assert llm.calls == []


def test_mode_b_game_has_no_free_text(setup):
    game, llm, _ = setup(llm_up=False)
    llm.up = True
    with pytest.raises(ValueError):
        game.submit_text("모두 잠들었다")


def test_game_is_lost_after_too_many_wrong_options(setup):
    game, _, _ = setup(llm_up=False)
    for left in reversed(range(config.MAX_WRONG_OPTIONS)):
        assert not game.failed
        game.submit_option(pick(game, game.lock_keywords(["불면증", "잠"]), WRONG))
        assert game.wrong_options_left == left
    assert game.failed and not game.solved
    for action in (lambda: game.ask("문이 열렸나요?"), lambda: game.lock_keywords(["불면증", "잠"])):
        with pytest.raises(ValueError):
            action()


def test_missing_keywords_do_not_use_up_a_try(setup):
    game, _, _ = setup(llm_up=False)
    for _ in range(config.MAX_WRONG_OPTIONS + 1):
        game.submit_option(pick(game, game.lock_keywords(["불면증"]), RIGHT))
    assert not game.failed and game.wrong_options_left == config.MAX_WRONG_OPTIONS


def test_game_ends_when_solved(setup):
    game, _, _ = setup(llm_up=False)
    game.submit_option(pick(game, game.lock_keywords(["불면증", "잠"]), RIGHT))
    assert game.solved
    with pytest.raises(ValueError):
        game.ask("문이 열렸나요?")


def test_tutorial_wrong_answer_is_free(setup):
    game, _, _ = setup("case_000", llm_up=False)
    assert game.submit_option(pick(game, game.lock_keywords(["누수"]), WRONG)).penalty == 0
