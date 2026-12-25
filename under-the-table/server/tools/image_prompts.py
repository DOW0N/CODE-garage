"""이미지 생성 도구에 붙여 넣을 장면 그림 지시문을 출력한다: python -m tools.image_prompts [case_id ...]"""
import sys

import config
from engine.cases import load_case

for case_id in sys.argv[1:] or sorted(p.stem for p in config.CASES_DIR.glob("case_???.json")):
    case = load_case(case_id)
    print(f"## {case_id} {case['title']}\n\n```text\n{case['images']['scene']['prompt']}\n\n{config.IMAGE_LAYOUT}\n\n{config.IMAGE_STYLE}\n```\n")
