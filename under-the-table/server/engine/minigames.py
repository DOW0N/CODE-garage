"""브로커의 미니게임. 정답은 서버에만 두고, 화면에는 view()만 보낸다."""
import random
import time

import config
from engine.cases import RuleError
from engine.matcher import normalize

INITIALS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
NAMES = ("기역 쌍기역 니은 디귿 쌍디귿 리을 미음 비읍 쌍비읍 시옷 쌍시옷 이응 지읒 쌍지읒 치읓 키읔 티읕 피읖 히읗").split()
SHIFT_ORDER = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ"


def _split(syllable: str) -> tuple[str, int]:
    """초성과 나머지(모음·받침 번호). 한글 음절이 아니면 초성이 빈 문자열이다."""
    code = ord(syllable) - 0xAC00
    return (INITIALS[code // 588], code % 588) if 0 <= code < 11172 else ("", 0)


def _join(initial: str, rest: int) -> str:
    return chr(0xAC00 + INITIALS.index(initial) * 588 + rest)


def cipher_text(case: dict, level: int) -> str:
    """암호 문제의 원문. 낱자는 암호로 바꿀 수 없어 그대로 드러나므로 초성을 이름으로만 쓴다."""
    hint = next(h for h in case["hints"] if h["level"] == level)
    if "text" in hint:
        return hint["text"]
    return "초성은 " + " ".join(NAMES[INITIALS.index(c)] for c in _initials(case, hint))


def hint_text(case: dict, level: int) -> str:
    """플레이어에게 보여주는 힌트. 예: 초성은 ㄴ ㅅ(니은 시옷)"""
    text = cipher_text(case, level)
    hint = next(h for h in case["hints"] if h["level"] == level)
    if "text" in hint:
        return text
    return f"초성은 {' '.join(_initials(case, hint))}({text.removeprefix('초성은 ')})"


def _initials(case: dict, hint: dict) -> list[str]:
    return [initial for c in case["keywords"][hint["keyword_index"]]["word"] if (initial := _split(c)[0])]


class Minigame:
    kind = ""

    def __init__(self, now=time.time):
        self.now, self.deadline = now, now() + config.MINIGAME_SECONDS
        self._status = "playing"  # playing | won | lost

    def dump(self) -> dict:
        return {"kind": self.kind, "state": {k: v for k, v in vars(self).items() if k != "now"}}

    @property
    def status(self) -> str:
        if self._status == "playing" and self.now() > self.deadline:
            self._status = "lost"
        return self._status

    def view(self) -> dict:
        return {"kind": self.kind, "status": self.status, "seconds_left": max(0, round(self.deadline - self.now()))}

    def submit(self, text: str) -> dict:
        if self._status != "playing":
            raise RuleError("이미 끝난 미니게임입니다")
        if self.status == "lost":
            return {"status": "lost"}
        return self._check(text)


class Cipher(Minigame):
    """초성만 바꾼 힌트 문장을 해독한다. 기회는 한 번이다."""
    kind = "cipher"

    def __init__(self, text: str, rng=random, now=time.time):
        super().__init__(now)
        self.text = text
        self._puzzle = rng.choice([self._shift, self._number])(rng)

    def _shift(self, rng) -> dict:
        key = rng.randint(1, 3)

        def encode(c):
            initial, rest = _split(c)
            if initial not in SHIFT_ORDER or not initial:
                return c
            return _join(SHIFT_ORDER[(SHIFT_ORDER.index(initial) + key) % len(SHIFT_ORDER)], rest)

        return {"method": "shift", "key": key, "order": SHIFT_ORDER, "cipher": "".join(map(encode, self.text)),
                "clue": f"열쇠는 {key}. 초성을 {key}칸 앞으로 되돌려라. 쌍자음은 그대로다."}

    def _number(self, rng) -> dict:
        used = sorted({_split(c)[0] for c in self.text} - {""})
        table = dict(enumerate(rng.sample(used, len(used)), 1))
        number = {initial: n for n, initial in table.items()}

        def encode(c):
            initial, rest = _split(c)
            return f"{number[initial]}{_join('ㅇ', rest)}" if initial else c

        return {"method": "number", "table": table,
                "cipher": " ".join("·".join(map(encode, word)) for word in self.text.split()),
                "clue": "숫자를 표의 초성으로 바꿔 뒤 글자의 ㅇ 자리에 넣어라."}

    def view(self) -> dict:
        return {**super().view(), **self._puzzle}

    def _check(self, text: str) -> dict:
        self._status = "won" if normalize(text) == normalize(self.text) else "lost"
        return {"status": self._status}


def score(secret: str, guess: str) -> tuple[int, int]:
    strikes = sum(a == b for a, b in zip(secret, guess))
    return strikes, len(set(secret) & set(guess)) - strikes


class Safe(Minigame):
    """서로 다른 숫자 3자리를 맞히는 숫자 야구."""
    kind = "safe"

    def __init__(self, rng=random, now=time.time):
        super().__init__(now)
        self.secret = "".join(rng.sample("0123456789", 3))
        self.history: list[dict] = []

    def view(self) -> dict:
        return {**super().view(), "left": config.SAFE_TRIES - len(self.history), "history": self.history}

    def _check(self, text: str) -> dict:
        guess = text.strip()
        if len(guess) != 3 or len(set(guess)) != 3 or not set(guess) <= set("0123456789"):
            raise RuleError("서로 다른 숫자 3개를 입력해 주세요")
        strikes, balls = score(self.secret, guess)
        self.history.append({"guess": guess, "strikes": strikes, "balls": balls})
        left = config.SAFE_TRIES - len(self.history)
        self._status = "won" if strikes == 3 else "playing" if left else "lost"
        return {"status": self._status, "strikes": strikes, "balls": balls, "left": left}


def new_minigame(case: dict, level: int, rng=random.SystemRandom(), now=time.time) -> Minigame:
    """level번째 힌트를 건 미니게임을 무작위로 낸다."""
    if rng.random() < 0.5:
        return Cipher(cipher_text(case, level), rng, now)
    return Safe(rng, now)


def restore_minigame(data: dict, now=time.time) -> Minigame:
    """dump()로 저장한 미니게임을 이어 간다."""
    game = object.__new__({"cipher": Cipher, "safe": Safe}[data["kind"]])
    vars(game).update(data["state"], now=now)
    return game
