import re
from dataclasses import dataclass, field

import numpy as np

import config
from engine.cases import contains_keyword

NEGATION = re.compile(r"(?:^|\s)(?:안|못)\s|못[했하]|지\s*(?:않|못|말)|없|아니[었였다]|아닌")
SOME = re.compile(r"일부|절반|반만|몇몇|한 명만|한명만")
OPPOSITES = [tuple(map(re.compile, pair)) for pair in [
    (r"살아|생존", r"죽|사망"), (r"남자|남성", r"여자|여성"), (r"위층|윗집|위에서", r"아래층|아랫집|아래에서"),
    (r"실내|집 안|안에서", r"실외|집 밖|밖에서|바깥|야외"), (r"낮", r"밤"), (r"성공", r"실패"),
    (r"기뻐|기쁘|기쁜|행복|만족|웃", r"슬프|슬퍼|슬픈|화가|화를|실망|불만|울"),
    (r"올라", r"내려"), (r"맑", r"흐리|흐렸|비가"), (r"알고|알았", r"모르|몰랐"), (r"좋", r"나쁘|나빴|싫"),
    (r"많", r"적었|적은"), (r"처음|시작", r"마지막|끝"), (r"켜|켰", r"끄|껐|꺼"),
]]
# "~해서, ~지만, ~는 바람에"로 이어진 질문은 주장이 둘이라, 한쪽만 맞는 질문으로 확정하면 안 된다. "거실에서"는 뺀다
JOINED = re.compile(r"(?<![에디])서(?=[\s,])|지만(?=[\s,])|바람에(?=\s)")
NUMBERS = {"한": 1, "하나": 1, "혼자": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "네": 4, "넷": 4, "다섯": 5,
           "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10}
COUNTED = re.compile(r"(?:^|\s)(한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s?(?=명|개|번|사람|시|살|층|마리|대|장|잔|달|곳)"
                     r"|(?:^|\s)(하나|혼자|둘|셋|넷)(?=[이은는을의다\s]|$)")
SUBJECT = re.compile(r"([가-힣]{2,}?)(?:이|가|은|는)(?=\s)")
OBJECT = re.compile(r"([가-힣]{2,}?)(?:을|를)(?=\s)")


# 뜻이 같은 낱말. 여기에 없는 낱말이 다르면 다른 질문으로 본다. 틀린 답보다 "다시 묻기"가 낫기 때문이다
SYNONYMS = {w: group[0] for group in (g.split() for g in (
    "위층 윗집 위층집", "관객 청중 손님", "공연 연주회 음악회 콘서트", "피아니스트 연주자", "목적 목표", "때문 탓",
    "잠들 잠들어 잠든 자 잠자", "죽 죽어 죽은 사망", "쓰 써 쓴", "펴 편", "새 샌", "젖 젖어 젖은", "알 아", "나 난",
    "기쁘 기뻐 기쁜 기뻐해", "치 쳐 친", "오 와 온", "끄 꺼 끈", "태우 태워 태운", "고맙 고마워 고마운",
)) for w in group}
FILLER = set("혹시 정말 정말로 진짜 진짜로 실제 실제로 그 이 저 그날 그때 모두 전부 다 것 게 거 걸 건 사람 상태 중 있 있어 하 해 한 되 돼 안 못 않 않아 "
             "아니 없 없어 명 개 번 마리".split())
FINAL = re.compile(r"(?:이었|였)?(?:나요|습니까|한가요|인가요|은가요|던가요|가요|을까요|까요|이에요|예요|어요|아요|죠|니|냐|야|어|요)$")
PARTICLE = re.compile(r"들?(?:에서는|이랑|랑|에서|에게|한테|으려고|려고|다가|면서|으로|까지|부터|이나|이|가|은|는|을|를|의|에|로|와|과|도|만|던|고|지)$|들$")


def _stem(word: str) -> str:
    for ending in (PARTICLE, re.compile(r"(?:했|하|한|해|이었|였)$")):
        shorter = ending.sub("", word)
        word = shorter or word
    code = ord(word[-1]) - 0xAC00
    if 0 <= code < 11172:
        lead, vowel, final = code // 588, code // 28 % 21, code % 28
        if final == 20:  # 과거형 받침 ㅆ: 샜 → 새
            final = 0
        if len(word) > 1 and vowel == 6 and final == 0:  # 열려 → 열리
            vowel = 20
        if len(word) > 1 and vowel == 20 and final == 4:  # 열린 → 열리
            final = 0
        word = word[:-1] + chr(0xAC00 + (lead * 21 + vowel) * 28 + final)
    return SYNONYMS.get(word, word)


def _content(text: str) -> set[str]:
    words = re.sub(r"[?？!.,~]", " ", re.sub(r"\d+", " ", COUNTED.sub(" ", text))).split()
    if words:
        words[-1] = FINAL.sub("", words[-1])
    stems = {_stem(w) for w in words if w}
    return stems - FILLER


def normalize(text: str) -> str:
    return re.sub(r"[\s?？!.,~]", "", text)


def _numbers(text: str) -> set[int]:
    words = (a or b for a, b in COUNTED.findall(text))
    return {int(n) for n in re.findall(r"\d+", text)} | {NUMBERS[w] for w in words}


def _glued_negation(a: str, b: str) -> bool:
    """띄어 쓰지 않은 부정: "안들어"와 "들어"."""
    words = b.split()
    return any(len(t) > 2 and t[0] in "안못" and any(w.startswith(t[1:3]) for w in words) for t in a.split())


def meaning_differs(a: str, b: str) -> bool:
    negated = [bool(NEGATION.search(a)) ^ _glued_negation(a, b), bool(NEGATION.search(b)) ^ _glued_negation(b, a)]
    if negated[0] != negated[1] or _numbers(a) != _numbers(b) or any(
            bool(p.search(a)) != bool(p.search(b)) for p in (SOME, JOINED)):
        return True
    for left, right in OPPOSITES:
        sides = [(bool(left.search(t)), bool(right.search(t))) for t in (a, b)]
        if set(sides) == {(True, False), (False, True)}:
            return True
    if _content(a) != _content(b):
        return True
    return bool(set(SUBJECT.findall(a)) & set(OBJECT.findall(b)) or set(OBJECT.findall(a)) & set(SUBJECT.findall(b)))


@dataclass
class Match:
    level: str  # high | mid | low
    score: float
    entry: dict | None = None
    candidates: list[dict] = field(default_factory=list)


class Matcher:
    def __init__(self, case: dict, entries: list[dict], embed):
        self.case, self.entries, self.embed = case, list(entries), embed
        self.vectors = embed([e["q"] for e in entries])

    def add(self, entry: dict) -> None:
        self.vectors = np.vstack([self.vectors, self.embed([entry["q"]])])
        self.entries = [*self.entries, entry]  # 복사본끼리 목록을 공유하지 않게 새로 만든다

    def lookup(self, question: str) -> Match:
        for entry in self.entries:
            if normalize(entry["q"]) == normalize(question):
                return Match("high", 1.0, entry)
        scores = self.vectors @ self.embed([question])[0]
        order = np.argsort(-scores)
        top = float(scores[order[0]])
        if top < config.SIM_B:
            return Match("low", top)
        same = [i for i in order if scores[i] >= config.SIM_A and not meaning_differs(question, self.entries[i]["q"])]
        if same and len({self.entries[i]["answer"] for i in same}) == 1:
            return Match("high", float(scores[same[0]]), self.entries[same[0]])
        return Match("mid", top, candidates=self._candidates(question, scores, order))

    def similar(self, question: str) -> list[dict]:
        """LLM이 판정 기준으로 삼을 비슷한 질문과 답. 검수 전 LLM 답변은 틀릴 수 있어 뺀다."""
        order = np.argsort(-(self.vectors @ self.embed([question])[0]))
        reviewed = [self.entries[i] for i in order if self.entries[i]["status"] != "pending"]
        return [{"q": e["q"], "answer": e["answer"]} for e in reviewed[:config.EXAMPLE_COUNT]]

    def _candidates(self, question: str, scores, order) -> list[dict]:
        said = contains_keyword(self.case, question)
        hints = [w for w in self.case.get("spoilers", []) if w not in question]
        picked = []
        for i in order:
            entry = self.entries[i]
            if scores[i] < config.SIM_B or len(picked) == config.CANDIDATE_COUNT:
                break
            # 검수 전 질문은 다른 플레이어의 글이고, 새 키워드가 든 질문은 공짜 힌트가 된다
            if entry["status"] == "pending" or contains_keyword(self.case, entry["q"]) - said or any(w in entry["q"] for w in hints):
                continue
            # 말투만 다른 같은 질문으로 세 칸을 채우지 않는다
            if any(self.entries[j]["answer"] == entry["answer"] and self.vectors[i] @ self.vectors[j] >= config.SIM_SAME
                   for j in picked):
                continue
            picked.append(i)
        return [self.entries[i] for i in picked]
