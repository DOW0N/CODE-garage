"""임베딩 모델(약 440MB)을 받는다: python -m tools.get_model"""
import httpx

import config

BASE = "https://huggingface.co/jhgan/ko-sroberta-multitask/resolve/main/"
FILES = {"onnx/model.onnx": 440390326, "tokenizer.json": 495027}


def main():
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, size in FILES.items():
        target = config.MODEL_DIR / name.split("/")[-1]
        if target.exists():
            print(f"{name}: 이미 있습니다")
            continue
        part = target.with_suffix(".part")
        with httpx.stream("GET", BASE + name, follow_redirects=True, timeout=60) as response, part.open("wb") as out:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                out.write(chunk)
        if part.stat().st_size != size:
            raise SystemExit(f"{name}: 크기가 다릅니다. 다시 실행하세요")
        part.rename(target)
        print(f"{name}: 완료")


if __name__ == "__main__":
    main()
