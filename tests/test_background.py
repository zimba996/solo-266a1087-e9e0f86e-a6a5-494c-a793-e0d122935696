"""full 模式后台试跑管理器与 HTTP 端点测试。

通过给 ``FullTrainer.compute_next`` 打补丁，在每批计算处加入事件门控，
从而确定性地复现「首批计算中查询 / 收尾」「迟到结果丢弃」「批次失败」等竞态场景，
不依赖墙钟时间与 sleep。
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.background import manager as background_manager
from app.main import app
from app.model import FullTrainer, train

client = TestClient(app)


def _payload(seed=42, n_batches=5, batch_size=8, input_dim=10, num_classes=4):
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(n_batches):
        batches.append({
            "x": rng.normal(size=(batch_size, input_dim)).tolist(),
            "y": rng.integers(0, num_classes, size=batch_size).tolist(),
        })
    return {
        "seed": seed,
        "batches": batches,
        "hidden_sizes": [16, 16, 16, 16],
        "num_classes": num_classes,
        "keep_prob": 0.5,
        "learning_rate": 0.01,
    }


def _build_trainer(payload):
    return FullTrainer(
        batches=[{"x": np.asarray(b["x"]), "y": np.asarray(b["y"])}
                 for b in payload["batches"]],
        seed=payload["seed"],
        hidden_sizes=payload["hidden_sizes"],
        num_classes=payload["num_classes"],
        keep_prob=payload["keep_prob"],
        learning_rate=payload["learning_rate"],
    )


class ControlledCompute:
    """把每批 compute_next 变成「进门等放行」的可门控计算。

    逐批事件保证单批精确放行；全局兜底事件供 release_all 放行那些测试侧
    尚未显式建过事件的后续批次。
    """

    def __init__(self, monkeypatch, fail_at=None):
        self.entered: dict[int, threading.Event] = {}
        self.releases: dict[int, threading.Event] = {}
        self._release_all = threading.Event()
        self.fail_at = fail_at
        orig = FullTrainer.compute_next

        def gated_compute(trainer):
            idx = trainer.next_index
            self.entered.setdefault(idx, threading.Event()).set()
            per = self.releases.setdefault(idx, threading.Event())
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if per.is_set() or self._release_all.is_set():
                    break
                time.sleep(0.01)
            else:
                raise RuntimeError("测试门控等待超时")
            if self.fail_at == idx:
                raise RuntimeError("模拟批次失败")
            return orig(trainer)

        monkeypatch.setattr(FullTrainer, "compute_next", gated_compute)

    def wait_enter(self, idx):
        event = self.entered.setdefault(idx, threading.Event())
        assert event.wait(10), f"批 {idx} 未在超时内开始"

    def release(self, idx):
        """只放行指定批次（调用前应先 wait_enter，确保工作线程已在等待）。"""
        self.releases.setdefault(idx, threading.Event()).set()

    def release_all(self):
        """放行当前及之后所有批次。"""
        self._release_all.set()


@pytest.fixture(autouse=True)
def _isolated_slot():
    background_manager.reset()
    yield
    # 让可能仍阻塞在门控上的工作线程得以退出
    background_manager.reset()


def _submit(payload):
    run, busy = background_manager.submit(_build_trainer(payload))
    assert busy is None
    return run


def _wait_status(run_id, expected, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = background_manager.status(run_id)
        if snap["status"] == expected:
            return snap
        time.sleep(0.01)
    raise AssertionError(f"任务 {run_id} 未在 {timeout}s 内进入 {expected}")


# --------------------------------------------------------------------------- #
# 管理器行为
# --------------------------------------------------------------------------- #
def test_submit_exposes_initial_weights_and_empty_losses(monkeypatch):
    payload = _payload()
    ctl = ControlledCompute(monkeypatch)
    run = _submit(payload)

    ctl.wait_enter(0)  # 首批仍在计算
    snap = background_manager.status(run.run_id)
    assert snap["status"] == "running"
    assert snap["completed_batches"] == 0
    assert snap["total_batches"] == 5
    assert snap["losses"] == []
    assert snap["failed"] is False
    assert snap["error"] is None
    # 首批未完成：取回的是初始权重
    ref = _build_trainer(payload)
    assert snap["weights"] == ref.snapshot_weights()

    ctl.release_all()


def test_progress_and_per_batch_losses_match_sync_engine(monkeypatch):
    payload = _payload(seed=7, n_batches=4)
    ctl = ControlledCompute(monkeypatch)
    run = _submit(payload)
    ref = _build_trainer(payload)

    for idx in range(3):
        ctl.wait_enter(idx)
        ctl.release(idx)
        # 等下一批进门，确保上一批已在锁内确认
        ctl.wait_enter(idx + 1)
        ref.step()
        snap = background_manager.status(run.run_id)
        assert snap["completed_batches"] == idx + 1
        assert snap["losses"] == ref.losses
        assert snap["weights"] == ref.snapshot_weights()

    # 与同步 /train 的 full 路径逐位一致
    sync_result = train(
        batches=[{"x": np.asarray(b["x"]), "y": np.asarray(b["y"])}
                 for b in payload["batches"]],
        seed=payload["seed"], mode="full", keep_layers=None,
        hidden_sizes=payload["hidden_sizes"], num_classes=payload["num_classes"],
        keep_prob=payload["keep_prob"], learning_rate=payload["learning_rate"],
    )
    ctl.release(3)
    final = _wait_status(run.run_id, "completed")
    assert final["completed_batches"] == 4
    assert final["losses"] == sync_result.losses
    assert final["weights"] == sync_result.weights
    assert final["peak_activation_bytes"] == sync_result.peak_bytes


def test_finalize_during_first_batch_returns_initial_state(monkeypatch):
    payload = _payload()
    ctl = ControlledCompute(monkeypatch)
    run = _submit(payload)
    ctl.wait_enter(0)

    accepted = background_manager.request_finalize(run.run_id)
    assert accepted["status"] == "finalizing"
    assert accepted["completed_batches"] == 0
    assert accepted["losses"] == []
    ref = _build_trainer(payload)
    assert accepted["weights"] == ref.snapshot_weights()

    # 放行当前批：迟到结果必须丢弃，任务收尾且首批永不确认
    ctl.release(0)
    finalized = _wait_status(run.run_id, "finalized")
    assert finalized["completed_batches"] == 0
    assert finalized["losses"] == []
    assert finalized["weights"] == ref.snapshot_weights()

    # 后续批次没有开跑
    assert 1 not in ctl.entered


def test_finalize_mid_run_keeps_last_confirmed_batch(monkeypatch):
    payload = _payload(seed=11, n_batches=5)
    ctl = ControlledCompute(monkeypatch)
    run = _submit(payload)
    ref = _build_trainer(payload)

    for idx in range(2):
        ctl.wait_enter(idx)
        ctl.release(idx)
        ctl.wait_enter(idx + 1)
        ref.step()

    # 批 2 计算中发起收尾
    ctl.wait_enter(2)
    accepted = background_manager.request_finalize(run.run_id)
    assert accepted["completed_batches"] == 2
    assert accepted["losses"] == ref.losses
    assert accepted["weights"] == ref.snapshot_weights()

    ctl.release(2)  # 批 2 的迟到结果
    finalized = _wait_status(run.run_id, "finalized")
    assert finalized["completed_batches"] == 2
    assert finalized["losses"] == ref.losses
    assert finalized["weights"] == ref.snapshot_weights()
    assert set(ctl.entered) == {0, 1, 2}  # 批 3、4 不再开跑


def test_repeated_fetch_and_idempotent_finalize(monkeypatch):
    payload = _payload(n_batches=3)
    ctl = ControlledCompute(monkeypatch)
    run = _submit(payload)

    ctl.wait_enter(0)
    first = background_manager.status(run.run_id)
    for _ in range(3):  # 终态前也可按编号重复取回
        assert background_manager.status(run.run_id) == first

    accepted = background_manager.request_finalize(run.run_id)
    ctl.release_all()
    _wait_status(run.run_id, "finalized")

    again = background_manager.request_finalize(run.run_id)  # 幂等
    assert again["status"] == "finalized"
    # 受理时首批仍在计算（峰值 0、状态 finalizing）；终态快照口径为收尾完成后
    assert accepted["status"] == "finalizing"
    assert accepted["peak_activation_bytes"] == 0
    assert again["completed_batches"] == accepted["completed_batches"]
    assert again["losses"] == accepted["losses"]
    assert again["weights"] == accepted["weights"]
    for _ in range(2):
        assert background_manager.status(run.run_id) == again


def test_single_slot_rejects_second_run_until_terminal(monkeypatch):
    payload = _payload(n_batches=3)
    ctl = ControlledCompute(monkeypatch)
    first = _submit(payload)
    ctl.wait_enter(0)

    second, busy = background_manager.submit(_build_trainer(payload))
    assert second is None and busy is first

    # 收尾结束后可受理新任务，旧编号随即失效
    background_manager.request_finalize(first.run_id)
    ctl.release_all()
    _wait_status(first.run_id, "finalized")

    new_run, replaced = background_manager.submit(_build_trainer(payload))
    assert replaced is not None and replaced.run_id == first.run_id
    assert new_run.run_id != first.run_id
    assert background_manager.status(first.run_id) is None
    ctl.release_all()


def test_batch_failure_preserves_last_complete_result(monkeypatch):
    payload = _payload(seed=3, n_batches=4)
    ctl = ControlledCompute(monkeypatch, fail_at=2)
    run = _submit(payload)
    ref = _build_trainer(payload)

    ctl.wait_enter(0); ctl.release(0)
    ctl.wait_enter(1); ctl.release(1)
    ctl.wait_enter(2); ref.step(); ref.step()
    ctl.release(2)  # 触发批 2 失败

    failed = _wait_status(run.run_id, "failed")
    assert failed["failed"] is True
    assert "模拟批次失败" in failed["error"]
    assert failed["completed_batches"] == 2
    assert failed["losses"] == ref.losses
    assert failed["weights"] == ref.snapshot_weights()
    assert set(ctl.entered) == {0, 1, 2}  # 失败后不再开跑


def test_failure_on_first_batch_returns_initial_state(monkeypatch):
    payload = _payload(n_batches=3)
    ctl = ControlledCompute(monkeypatch, fail_at=0)
    run = _submit(payload)
    ctl.wait_enter(0)
    ctl.release(0)

    failed = _wait_status(run.run_id, "failed")
    assert failed["failed"] is True
    assert failed["completed_batches"] == 0
    assert failed["losses"] == []
    ref = _build_trainer(payload)
    assert failed["weights"] == ref.snapshot_weights()


def test_finalize_takes_precedence_when_inflight_batch_also_fails(monkeypatch):
    # 批 1 会失败，但收尾先于其结果到达：按收尾语义丢弃，标 finalized 而非 failed
    payload = _payload(seed=5, n_batches=4)
    ctl = ControlledCompute(monkeypatch, fail_at=1)
    run = _submit(payload)
    ref = _build_trainer(payload)

    ctl.wait_enter(0); ctl.release(0)
    ctl.wait_enter(1); ref.step()  # 批 0 已确认，批 1 计算中（注定失败）

    accepted = background_manager.request_finalize(run.run_id)
    assert accepted["completed_batches"] == 1
    ctl.release(1)

    finalized = _wait_status(run.run_id, "finalized")
    assert finalized["failed"] is False and finalized["error"] is None
    assert finalized["completed_batches"] == 1
    assert finalized["losses"] == ref.losses
    assert set(ctl.entered) == {0, 1}  # 后续批次不再开跑


# --------------------------------------------------------------------------- #
# HTTP 端点
# --------------------------------------------------------------------------- #
def test_http_full_lifecycle_and_equivalence_with_sync_train():
    payload = _payload(seed=99, n_batches=6)
    resp = client.post("/train/background", json=payload)
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]
    # 小批次可能在响应返回前已完成若干批，这里只校验受理语义；
    # 「受理瞬间为初始状态」由 test_submit_exposes_initial_weights... 门控覆盖
    assert resp.json()["run_id"] == run_id
    assert resp.json()["total_batches"] == 6

    final = _wait_status(run_id, "completed")
    assert final["total_batches"] == 6

    sync = client.post("/train", json={**payload, "mode": "full"}).json()
    assert final["losses"] == sync["losses"]
    assert final["weights"] == sync["final_weights"]

    # 终态结果按编号重复取回
    again = client.get(f"/train/background/{run_id}")
    assert again.status_code == 200 and again.json() == final
    again_post = client.post(f"/train/background/{run_id}/finalize")
    assert again_post.status_code == 200 and again_post.json() == final


def test_http_finalize_during_first_batch(monkeypatch):
    payload = _payload(n_batches=4)
    ctl = ControlledCompute(monkeypatch)
    resp = client.post("/train/background", json=payload)
    run_id = resp.json()["run_id"]
    ctl.wait_enter(0)

    fin = client.post(f"/train/background/{run_id}/finalize")
    assert fin.status_code == 200
    assert fin.json()["completed_batches"] == 0
    assert fin.json()["losses"] == []

    ctl.release(0)
    finalized = _wait_status(run_id, "finalized")
    assert finalized["status"] == "finalized"
    assert finalized["completed_batches"] == 0


def test_http_conflict_unknown_id_and_validation_error(monkeypatch):
    ctl = ControlledCompute(monkeypatch)
    first = client.post("/train/background", json=_payload(n_batches=2))
    run_id = first.json()["run_id"]
    ctl.wait_enter(0)

    conflict = client.post("/train/background", json=_payload(seed=123, n_batches=2))
    assert conflict.status_code == 409
    assert run_id in conflict.json()["detail"]

    assert client.get("/train/background/nope").status_code == 404
    assert client.post("/train/background/nope/finalize").status_code == 404

    bad = _payload()
    bad["keep_prob"] = 1.5
    rejected = client.post("/train/background", json=bad)
    assert rejected.status_code == 400

    ctl.release_all()
    _wait_status(run_id, "completed")

def test_http_replaced_old_id_returns_404():
    first = client.post("/train/background", json=_payload(n_batches=1))
    old_id = first.json()["run_id"]
    _wait_status(old_id, "completed")

    second = client.post("/train/background", json=_payload(seed=555, n_batches=1))
    new_id = second.json()["run_id"]
    assert new_id != old_id
    assert client.get(f"/train/background/{old_id}").status_code == 404
    _wait_status(new_id, "completed")


def test_http_later_bad_batch_fails_at_runtime_and_keeps_prior_result():
    # 首批合法、第二批形状非法：受理成功（202），运行到第二批时失败
    payload = _payload(seed=8, n_batches=3)
    payload["batches"][1]["x"] = [[0.0] * 9]  # 输入维度 9 != 10
    resp = client.post("/train/background", json=payload)
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]
    failed = _wait_status(run_id, "failed")
    assert failed["failed"] is True
    assert "维度不一致" in failed["error"]
    assert failed["completed_batches"] == 1
    assert len(failed["losses"]) == 1
    # 结果仍可按编号重复取回
    again = client.get(f"/train/background/{run_id}")
    assert again.status_code == 200 and again.json() == failed


def test_http_first_bad_batch_rejected_at_submission():
    payload = _payload(n_batches=2)
    payload["batches"][0]["y"] = [99] * len(payload["batches"][0]["y"])  # 越界标签
    resp = client.post("/train/background", json=payload)
    assert resp.status_code == 400
    assert "标签" in resp.json()["detail"]
