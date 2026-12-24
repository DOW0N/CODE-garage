import time

import pytest

import config
from engine.embed import embed

pytestmark = pytest.mark.skipif(
    not (config.MODEL_DIR / "model.onnx").exists(),
    reason="임베딩 모델이 없습니다: python -m tools.get_model",
)


def test_same_meaning_scores_above_unrelated():
    v = embed(["봉투에 돈이 들어 있었나요?", "현금 봉투야?", "남자의 직업은 의사인가요?"])
    assert v.shape == (3, 768)
    assert v[0] @ v[0] == pytest.approx(1)
    assert v[0] @ v[1] > v[0] @ v[2]


def test_opposite_scores_below_paraphrase():
    v = embed(["두 사람은 아는 사이였나요?", "둘이 원래 알던 사이야?", "두 사람은 모르는 사이였나요?"])
    assert v[0] @ v[1] > v[0] @ v[2]


def test_batching_does_not_change_the_result():
    long = "여자는 비가 오는 날 우산을 쓰고 아주 오랫동안 밖에 서 있었나요?"
    assert embed(["비가 왔나요?"])[0] @ embed(["비가 왔나요?", long])[0] == pytest.approx(1, abs=1e-4)


def test_one_question_is_fast_enough():
    embed(["준비"])
    start = time.perf_counter()
    embed(["봉투에 돈이 들어 있었나요?"])
    assert time.perf_counter() - start < 0.5
