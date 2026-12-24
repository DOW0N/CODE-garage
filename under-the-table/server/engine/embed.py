from functools import cache

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

import config

PAD_ID = 1


@cache
def _load():
    if not (config.MODEL_DIR / "model.onnx").exists():
        raise RuntimeError("임베딩 모델이 없습니다. 먼저 실행하세요: python -m tools.get_model")
    session = onnxruntime.InferenceSession(config.MODEL_DIR / "model.onnx", providers=["CPUExecutionProvider"])
    return Tokenizer.from_file(str(config.MODEL_DIR / "tokenizer.json")).compile(), session


def embed(texts: list[str]) -> np.ndarray:
    tokenizer, session = _load()
    # e5 모델은 문장 앞에 "query: "를 붙여 학습되었다
    encoded = tokenizer.encode_batch([f"query: {t}" for t in texts], padding=None)
    width = max(len(e.ids) for e in encoded)
    ids = np.array([e.ids + [PAD_ID] * (width - len(e.ids)) for e in encoded], dtype=np.int64)
    mask = (ids != PAD_ID).astype(np.int64)
    inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
    hidden = session.run(None, {i.name: inputs[i.name] for i in session.get_inputs()})[0]
    pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
