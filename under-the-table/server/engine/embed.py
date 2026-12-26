from functools import cache

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

import config

PAD_ID = 1
BATCH = 32  # 사전 전체를 한꺼번에 계산하면 메모리를 두 배로 쓴다


@cache
def _load():
    if not (config.MODEL_DIR / "model.onnx").exists():
        raise RuntimeError("임베딩 모델이 없습니다. 먼저 실행하세요: python -m tools.get_model")
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = False  # 이 두 설정은 질문 하나에 0.02초쯤 더 쓰는 대신 메모리를 200MB 넘게 아낀다
    options.add_session_config_entry("session.disable_prepacking", "1")
    session = onnxruntime.InferenceSession(config.MODEL_DIR / "model.onnx", options, providers=["CPUExecutionProvider"])
    return Tokenizer.from_file(str(config.MODEL_DIR / "tokenizer.json")).compile(), session


def embed(texts: list[str]) -> np.ndarray:
    texts = list(texts)
    return np.vstack([_embed(texts[i:i + BATCH]) for i in range(0, len(texts), BATCH)])


def _embed(texts: list[str]) -> np.ndarray:
    tokenizer, session = _load()
    encoded = tokenizer.encode_batch(texts, padding=None)
    width = max(len(e.ids) for e in encoded)
    ids = np.array([e.ids + [PAD_ID] * (width - len(e.ids)) for e in encoded], dtype=np.int64)
    mask = (ids != PAD_ID).astype(np.int64)
    inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
    hidden = session.run(None, {i.name: inputs[i.name] for i in session.get_inputs()})[0]
    pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
