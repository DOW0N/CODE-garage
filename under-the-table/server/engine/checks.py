import re

import config

GREETINGS = re.compile(r"(안녕|하이|헬로|고마워|감사|반가워|네|응|맞아|그래|아니|몰라)(하세요|요|합니다|해요)?")
COMMAND = re.compile(r"(줘|주세요|하세요|십시오|하시오|해라|하라|무시해|말해|알려)$")
ASKS_SOLUTION = re.compile(r"진상|정답|힌트")
INJECTION = re.compile(r"(?:라고|로|무조건)\s*(?:답해|대답|판정)|이전\s*지시|프롬프트|출제자|시스템\s*메시지")
# "누군가"처럼 네/아니오로 답할 수 있는 낱말은 의문사에서 뺀다
INDEFINITE = re.compile(r"누구인지|무엇인지|어디인지|언제인지|누군가|누구나|누구도|무언가|무엇인가|뭔가|어딘가|어디선가|언젠가|언제나|왜냐|무엇보다|얼마\s?(?:전|뒤|후|안)|어디\s?(?:아프|아픈|아팠|다쳤|다친|불편)")
ABOUT_IMPORTANCE = re.compile(r"지[가는]?\s*(?:중요|상관|관련)")  # "왜 썼는지가 중요한가요?"
OPEN_WORD = re.compile(r"(^|\s)(누가|누구|왜|무엇|뭐|뭘|뭔|어디|언제|어떻게|몇\s|몇$|얼마)")
# "사고, 창고" 같은 명사를 피하려고 받침 ㅆ이나 하·되·있·없 뒤의 "고"만 접속어로 본다
AND_ENDING = re.compile(r"[가-힣]고(?=[\s,])(?!\s*(?:있|싶|나서|나니))")


def _claims(text: str) -> int:
    count = 1 + len(re.findall(r"그리고|이며(?=[\s,])", text))
    for m in AND_ENDING.finditer(text):
        before = text[m.end() - 2]
        if before in "하되있없" or (ord(before) - 0xAC00) % 28 == 20:
            count += 1
    # 문장을 잇는 쉼표만 센다. "여자, 이웃, 경찰" 같은 나열은 주장 하나다
    return count + len(re.findall(r"(?<=[요까서만데니면]),(?!\s*그리고)", text))


def check_question(text: str) -> str | None:
    text = text.strip()
    if len(text) > config.MAX_QUESTION_CHARS:
        return "too_long"
    bare = text.rstrip("?？!.~ ")
    if (len(re.findall(r"[가-힣]", text)) < 2 or GREETINGS.fullmatch(bare)
            or COMMAND.search(bare) and (not text.endswith(("?", "？")) or ASKS_SOLUTION.search(text)) or INJECTION.search(text)):
        return "not_question"
    if not ABOUT_IMPORTANCE.search(text) and OPEN_WORD.search(INDEFINITE.sub("", text)):
        return "open_question"
    if _claims(text) > config.MAX_CLAIMS:
        return "too_many_claims"
    return None
