"""FastAPI 训练试跑接口。

端点
----
``GET  /health``                         健康检查
``POST /train``                          单次训练试跑（full / checkpoint 两种模式）
``POST /train/compare``                  相同种子与批次下同时跑两种模式，核对逐步损失与
                                         最终权重，并返回内存峰值与重算次数对比
``POST /train/background``               受理一项 full 模式后台试跑（单实例同时只跑一项）
``GET  /train/background/{run_id}``      查询后台试跑进度（已完成批数、逐批损失、当前权重）
``POST /train/background/{run_id}/finalize``  收尾：返回受理时已确认完成的最后一批结果
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .background import manager as background_manager
from .model import NUM_WEIGHT_LAYERS, FullTrainer, TrainResult, train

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


class BackgroundTrainRequest(BaseModel):
    """full 模式后台试跑请求（不含 mode：后台仅支持 full）。"""

    seed: int = Field(..., description="随机种子，同时控制初始化与 dropout 掩码")
    batches: List[Batch] = Field(..., min_length=1, description="按训练顺序排列的带标签批次")
    hidden_sizes: List[int] = Field(
        default_factory=lambda: [16, 16, 16, 16],
        description="四个隐藏层的宽度（必须恰好 4 个）",
    )
    num_classes: Optional[int] = Field(None, description="类别数；缺省由标签自动推断")
    keep_prob: float = Field(0.5, description="dropout 保留概率，范围 (0, 1]")
    learning_rate: float = Field(0.01, description="SGD 学习率")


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


# --------------------------------------------------------------------------- #
# full 模式后台试跑
# --------------------------------------------------------------------------- #
def _build_trainer(req: BackgroundTrainRequest) -> FullTrainer:
    """构造逐批训练器；入参非法时抛出 ValueError（路由层转 400）。"""
    return FullTrainer(
        batches=_to_engine_batches(req.batches),
        seed=req.seed,
        hidden_sizes=req.hidden_sizes,
        num_classes=req.num_classes,
        keep_prob=req.keep_prob,
        learning_rate=req.learning_rate,
    )


@app.post("/train/background", status_code=202)
def start_background_train(req: BackgroundTrainRequest) -> dict:
    try:
        trainer = _build_trainer(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    run, busy = background_manager.submit(trainer)
    if run is None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"已有后台试跑 {busy.run_id} 处于 {busy.status} 状态，"
                "单实例同时只跑一项；请先收尾或等待其结束"
            ),
        )
    return _bg_snapshot(run)


def _bg_snapshot(run) -> dict:
    with run.lock:
        return run.snapshot()


@app.get("/train/background/{run_id}")
def get_background_train(run_id: str) -> dict:
    snapshot = background_manager.status(run_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail=f"后台试跑 {run_id} 不存在或已被新受理顶替")
    return snapshot


@app.post("/train/background/{run_id}/finalize")
def finalize_background_train(run_id: str) -> dict:
    snapshot = background_manager.request_finalize(run_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail=f"后台试跑 {run_id} 不存在或已被新受理顶替")
    return snapshot
