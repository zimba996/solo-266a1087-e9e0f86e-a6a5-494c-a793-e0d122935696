"""full 模式后台试跑的单例任务管理器。

语义（与产品约定一一对应）
--------------------------
* 单实例同时只允许一项后台试跑：已有任务处于非终态（``running`` /
  ``finalizing``）时再次提交会被拒绝；任务进入终态（``completed`` /
  ``finalized`` / ``failed``）后，下一次受理会顶替它，旧编号随即失效。
* 任务在独立线程中按提交顺序逐批推进；每个批次先完成前向/反传，再在锁内
  提交 SGD 更新并登记为「已确认完成」，因此查询到的已完成批数与逐批损失、
  权重快照始终互相对应。
* 收尾（finalize）只设置停止请求并立即返回**受理时刻**已确认完成的最后一批
  权重与截至该批的损失：首批未完成时返回初始权重与空损失。正在计算的当前批
  其迟到结果会被丢弃（不提交更新、不登记损失），后续批次不再开跑。
* 某批计算失败时保留最后一份完整结果（首批即失败则为初始权重 + 空损失），
  任务标记为 ``failed`` 并附上错误信息，线程结束。
* 终态任务的结果可按同一编号重复取回，直到下一次受理顶替它。
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Optional

from .model import FullTrainer

# 任务状态
RUNNING = "running"          # 仍在按批推进
FINALIZING = "finalizing"    # 已受理收尾，等待当前批结束
COMPLETED = "completed"      # 所有批次自然跑完
FINALIZED = "finalized"      # 收尾后结束（可能提前截断）
FAILED = "failed"            # 某批计算失败
TERMINAL_STATES = frozenset({COMPLETED, FINALIZED, FAILED})


@dataclass
class BackgroundRun:
    run_id: str
    trainer: FullTrainer
    lock: threading.Lock = field(default_factory=threading.Lock)
    status: str = RUNNING
    stop_requested: bool = False
    error: Optional[str] = None

    # ---- 以下字段仅允许在持锁状态下读取/修改 ----
    def snapshot(self) -> dict:
        """生成与 FastAPI 响应同构的状态快照（调用方必须持有 lock）。"""
        completed = self.trainer.completed_batches
        return {
            "run_id": self.run_id,
            "status": self.status,
            "total_batches": self.trainer.total_batches,
            "completed_batches": completed,
            "losses": list(self.trainer.losses),
            "weights": self.trainer.snapshot_weights(),
            "peak_activation_bytes": self.trainer.peak_bytes,
            "layer_sizes": list(self.trainer.layer_sizes),
            "failed": self.status == FAILED,
            "error": self.error,
        }


class BackgroundRunManager:
    """进程内单例：管理至多一项后台试跑的生命周期。"""

    def __init__(self) -> None:
        self._slot_lock = threading.Lock()
        self._current: Optional[BackgroundRun] = None

    # ------------------------------------------------------------------ #
    # 受理
    # ------------------------------------------------------------------ #
    def submit(self, trainer: FullTrainer) -> tuple[BackgroundRun, Optional[BackgroundRun]]:
        """受理一项新试跑并启动后台线程。

        返回 ``(新任务, 被顶替的旧任务)``；若当前已有非终态任务则返回
        ``(None, 当前任务)`` 表示拒绝受理。
        """
        with self._slot_lock:
            if self._current is not None and self._current.status not in TERMINAL_STATES:
                return None, self._current
            replaced = self._current
            run = BackgroundRun(run_id=uuid.uuid4().hex, trainer=trainer)
            self._current = run
        thread = threading.Thread(
            target=self._worker, args=(run,), name=f"bg-train-{run.run_id[:8]}", daemon=True
        )
        thread.start()
        return run, replaced

    def get(self, run_id: str) -> Optional[BackgroundRun]:
        with self._slot_lock:
            run = self._current
            if run is not None and run.run_id == run_id:
                return run
        return None

    def reset(self) -> None:
        """仅供测试隔离使用：清空当前任务槽。"""
        with self._slot_lock:
            if self._current is not None and self._current.status not in TERMINAL_STATES:
                with self._current.lock:
                    self._current.stop_requested = True
            self._current = None

    # ------------------------------------------------------------------ #
    # 查询 / 收尾
    # ------------------------------------------------------------------ #
    def status(self, run_id: str) -> Optional[dict]:
        run = self.get(run_id)
        if run is None:
            return None
        with run.lock:
            return run.snapshot()

    def request_finalize(self, run_id: str) -> Optional[dict]:
        """受理收尾：登记停止请求并返回受理时刻的快照。

        终态任务重复调用是幂等的，直接返回当前快照、不改状态。
        """
        run = self.get(run_id)
        if run is None:
            return None
        with run.lock:
            if run.status == RUNNING:
                run.stop_requested = True
                run.status = FINALIZING
            return run.snapshot()

    # ------------------------------------------------------------------ #
    # 后台线程
    # ------------------------------------------------------------------ #
    def _worker(self, run: BackgroundRun) -> None:
        trainer = run.trainer
        while True:
            with run.lock:
                if run.stop_requested or run.status != RUNNING:
                    # 收尾在计算期间到达：后续批次不再开跑
                    self._finish_locked(run, FINALIZED)
                    return
                if not trainer.has_next():
                    self._finish_locked(run, COMPLETED)
                    return

            # 耗时计算放在锁外，允许查询与收尾在批次进行中并发访问
            idx = trainer.next_index
            try:
                trainer.compute_next()
            except Exception as exc:  # 批次失败：保留最后一份完整结果
                with run.lock:
                    if run.stop_requested:
                        # 收尾先到达：按收尾语义丢弃本批（无论成功与否），不标失败
                        trainer.tracker.reset_batch()
                        self._finish_locked(run, FINALIZED)
                    else:
                        run.error = f"批次 {idx} 计算失败：{exc}"
                        self._finish_locked(run, FAILED)
                return

            with run.lock:
                if run.stop_requested:
                    # 收尾先于本批完成到达：丢弃迟到结果，不提交、不登记
                    trainer.tracker.reset_batch()
                    self._finish_locked(run, FINALIZED)
                    return
                trainer.apply()

    @staticmethod
    def _finish_locked(run: BackgroundRun, status: str) -> None:
        if run.status not in TERMINAL_STATES:
            run.status = status


# 进程级单例，FastAPI 路由共用
manager = BackgroundRunManager()
