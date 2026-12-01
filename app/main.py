"""FastAPI 训练试跑接口。

端点
----
``GET  /health``         健康检查
``POST /train``          单次训练试跑（full / checkpoint 两种模式）
``POST /train/compare``  相同种子与批次下同时跑两种模式，核对逐步损失与最终权重，
                         并返回内存峰值与重算次数对比
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .model import NUM_WEIGHT_LAYERS, TrainResult, train

app = FastAPI(
    title="训练试跑 API（激活留存 / 重算对比）",
    version="1.0.0",
    description="四层隐藏层全连接网络，比较全激活留存与选择性留存（重算）的内存与计算量。",
)


class Batch(BaseModel):
    x: List[List[float]] = Field(..., description="特征，形状 [batch_size, input_dim]")
    y: List[int] = Field(..., description="类别标签，形状 [batch_size]")


class TrainRequest(BaseModel):
    seed: int = Field(..., description="随机种子，同时控制初始化与 dropout 掩码")
    batches: List[Batch] = Field(..., min_length=1, description="按训练顺序排列的带标签批次")
    mode: str = Field("full", description="full=保留全部激活；checkpoint=只保留指定层")
    keep_layers: Optional[List[int]] = Field(
        None,
        description=f"checkpoint 模式下长期保留输出的层号（1..{NUM_WEIGHT_LAYERS}）；"
        "输入始终保留；空列表/缺省表示除输入外不留任何层",
    )
    hidden_sizes: List[int] = Field(
        default_factory=lambda: [16, 16, 16, 16],
        description="四个隐藏层的宽度（必须恰好 4 个）",
    )
    num_classes: Optional[int] = Field(None, description="类别数；缺省由标签自动推断")
    keep_prob: float = Field(0.5, description="dropout 保留概率，范围 (0, 1]")
    learning_rate: float = Field(0.01, description="SGD 学习率")

    @field_validator("mode")
    @classmethod
    def _check_mode(cls, v: str) -> str:
        if v not in ("full", "checkpoint"):
            raise ValueError("mode 必须是 'full' 或 'checkpoint'")
        return v


class CompareRequest(BaseModel):
    seed: int
    batches: List[Batch]
    keep_layers: List[int] = Field(
        default_factory=lambda: [2],
        description="checkpoint 模式保留输出的层号；缺省只保留第 2 层",
    )
    hidden_sizes: List[int] = Field(default_factory=lambda: [16, 16, 16, 16])
    num_classes: Optional[int] = None
    keep_prob: float = 0.5
    learning_rate: float = 0.01


def _to_engine_batches(batches: List[Batch]) -> list[dict]:
    return [{"x": np.asarray(b.x, dtype=np.float64),
             "y": np.asarray(b.y, dtype=np.int64)} for b in batches]


def _serialize(result: TrainResult) -> dict:
    return {
        "losses": result.losses,
        "final_weights": result.weights,
        "peak_activation_bytes": result.peak_bytes,
        "recompute_count": result.recompute_count,
        "layer_sizes": result.layer_sizes,
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/train")
def run_train(req: TrainRequest) -> dict:
    try:
        result = train(
            batches=_to_engine_batches(req.batches),
            seed=req.seed,
            mode=req.mode,
            keep_layers=req.keep_layers,
            hidden_sizes=req.hidden_sizes,
            num_classes=req.num_classes,
            keep_prob=req.keep_prob,
            learning_rate=req.learning_rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _serialize(result)


@app.post("/train/compare")
def compare_train(req: CompareRequest) -> dict:
    engine_batches = _to_engine_batches(req.batches)
    common = dict(
        batches=engine_batches,
        seed=req.seed,
        keep_layers=req.keep_layers,
        hidden_sizes=req.hidden_sizes,
        num_classes=req.num_classes,
        keep_prob=req.keep_prob,
        learning_rate=req.learning_rate,
    )
    try:
        full = train(mode="full", **common)
        ckpt = train(mode="checkpoint", **common)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    losses_equal = np.allclose(np.asarray(full.losses), np.asarray(ckpt.losses), rtol=0.0,
                               atol=0.0)
    weights_equal = all(
        np.array_equal(np.asarray(p1["W"]), np.asarray(p2["W"]))
        and np.array_equal(np.asarray(p1["b"]), np.asarray(p2["b"]))
        for p1, p2 in zip(full.weights, ckpt.weights)
    )

    return {
        "keep_layers": req.keep_layers,
        "full": _serialize(full),
        "checkpoint": _serialize(ckpt),
        "losses_bitwise_equal": bool(losses_equal),
        "weights_bitwise_equal": bool(weights_equal),
        "peak_bytes_saved": full.peak_bytes - ckpt.peak_bytes,
        "extra_recomputations": ckpt.recompute_count - full.recompute_count,
    }
