"""激活与 dropout 掩码的字节峰值统计（仅统计这两类张量）。

设计说明
--------
* 用「命名条目」显式记录当前仍然存活的激活 / 掩码数组，每个名字一条，
  以 ``id(arr)`` 去重，防止同一数组被重复计入或重复释放。
* 每次分配 / 释放后刷新当前总字节数，并维护全流程（跨所有批次）峰值。
* 重算产生的临时激活在同一段内分配、段末释放，因此其峰值会自然计入；
  权重、偏置、梯度不在本统计范围内。
"""

from __future__ import annotations

from typing import Dict

import numpy as np


class MemoryTracker:
    """跟踪激活与 dropout 掩码合计占用的字节峰值。"""

    def __init__(self) -> None:
        # name -> ndarray，持有引用，保证数组在 free 之前不会被回收
        self._alive: Dict[str, np.ndarray] = {}
        self._ids: Dict[int, str] = {}
        self.current_bytes: int = 0
        self.peak_bytes: int = 0

    def allocate(self, name: str, arr: np.ndarray) -> np.ndarray:
        """登记一个存活的激活 / 掩码数组。"""
        if name in self._alive:
            raise KeyError(f"activation name already allocated: {name}")
        arr_id = id(arr)
        if arr_id in self._ids:
            raise KeyError(f"array already registered under name: {self._ids[arr_id]}")
        self._alive[name] = arr
        self._ids[arr_id] = name
        self.current_bytes += arr.nbytes
        if self.current_bytes > self.peak_bytes:
            self.peak_bytes = self.current_bytes
        return arr

    def free(self, name: str) -> None:
        """释放一个已登记的激活 / 掩码数组。"""
        arr = self._alive.pop(name, None)
        if arr is None:
            return
        self._ids.pop(id(arr), None)
        self.current_bytes -= arr.nbytes
        if self.current_bytes < 0:  # 防御性检查
            self.current_bytes = 0

    def alive_names(self) -> list[str]:
        return sorted(self._alive)

    def reset_batch(self) -> None:
        """批次结束时释放可能遗留的全部条目。"""
        for name in list(self._alive):
            self.free(name)
        assert self.current_bytes == 0
