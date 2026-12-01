"""后台试跑 API 演示：提交 full 模式后台任务，演示运行中查询与收尾。

仅依赖标准库（urllib），可直接在容器或本机运行：

    python examples/background_demo.py [--url http://localhost:8000]

演示流程
--------
1. 提交一项 5 批的后台试跑（大矩阵，让每批计算持续约 1 秒，便于观察）；
2. 首批计算中查询进度：已完成批数为 0、损失为空、权重为初始权重；
3. 在第 2 批计算中收尾，核对受理快照只含已确认完成的批次；
4. 演示单实例并发限制（409）与未知编号（404）；
5. 再提交一项小任务让其自然跑完，与同步 /train 的 full 结果按位核对；
6. 提交一项坏批次任务，演示失败时保留最后一份完整结果并标明 failed。
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request


def _request(method: str, url: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _submit(base: str, payload: dict, *, wait_free: bool = False, timeout: float = 60):
    """受理后台试跑；wait_free=True 时遇到 409 会等待槽位空闲后重试。"""
    deadline = time.monotonic() + timeout
    while True:
        status, body = _request("POST", f"{base}/train/background", payload)
        if status != 409 or not wait_free or time.monotonic() >= deadline:
            return status, body
        time.sleep(0.5)


def big_payload(seed: int = 42, n_batches: int = 10) -> dict:
    """计算密集型批次：加宽网络、加大批大小，让每批前向/反传约 1 秒量级。

    输入维度保持 256 以控制请求 JSON 体积，计算量集中在大批次与 4 个 512 宽隐藏层。
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(n_batches):
        batches.append({
            "x": rng.normal(size=(4096, 256)).tolist(),
            "y": rng.integers(0, 8, size=4096).tolist(),
        })
    return {
        "seed": seed,
        "batches": batches,
        "hidden_sizes": [512, 512, 512, 512],
        "num_classes": 8,
        "keep_prob": 0.7,
        "learning_rate": 0.02,
    }


def small_payload(seed: int = 7, n_batches: int = 3) -> dict:
    import numpy as np

    rng = np.random.default_rng(seed)
    batches = [{
        "x": rng.normal(size=(32, 12)).tolist(),
        "y": rng.integers(0, 4, size=32).tolist(),
    } for _ in range(n_batches)]
    return {
        "seed": seed,
        "batches": batches,
        "hidden_sizes": [16, 16, 16, 16],
        "num_classes": 4,
        "keep_prob": 0.5,
        "learning_rate": 0.01,
    }


def _print(title: str, status: int, body: dict, *, trim_weights: bool = True) -> None:
    shown = dict(body)
    if trim_weights and "weights" in shown:
        n_layers = len(shown["weights"])
        shown["weights"] = f"<{n_layers} 层 W/b，字段省略>"
    print(f"\n=== {title}（HTTP {status}）===")
    print(json.dumps(shown, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    # ---- 1. 受理后台试跑 --------------------------------------------------
    status, body = _submit(base, big_payload(), wait_free=True)
    _print("1. 受理后台试跑（202）", status, body)
    assert status == 202
    run_id = body["run_id"]

    # ---- 2. 运行中查询：等待「至少 1 批已确认、任务仍在跑」的稳定窗口 ----
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        status, body = _request("GET", f"{base}/train/background/{run_id}")
        if body["status"] == "running" and body["completed_batches"] >= 1:
            break
        time.sleep(0.2)
    _print("2. 运行中查询（后续批仍在计算，已确认结果可随时取回）", status, body)
    assert status == 200 and body["status"] == "running"
    assert body["completed_batches"] == len(body["losses"]) >= 1
    assert len(body["weights"]) == 5
    in_flight = body["completed_batches"]

    # 再查一次：逐批损失随进度增长，已完成批数单调不减
    time.sleep(1.0)
    _, later = _request("GET", f"{base}/train/background/{run_id}")
    _print("3. 一秒后再次查询（已完成批数与逐批损失增长）", 200, later)
    assert later["completed_batches"] >= in_flight
    assert later["losses"][:in_flight] == body["losses"]

    # ---- 3. 收尾：返回受理时刻已确认完成的最后一批 ------------------------
    status, accepted = _request("POST", f"{base}/train/background/{run_id}/finalize")
    _print("4. 收尾受理（返回受理时已确认完成的最后一批权重与损失）", status, accepted)
    assert status == 200
    confirmed = accepted["completed_batches"]
    assert len(accepted["losses"]) == confirmed

    # 轮询直到工作线程真正结束
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        _, body = _request("GET", f"{base}/train/background/{run_id}")
        if body["status"] == "finalized":
            break
        time.sleep(0.2)
    _print("5. 收尾完成后的状态（迟到结果已丢弃，后续批次未开跑）", 200, body)
    assert body["status"] == "finalized"
    assert body["completed_batches"] == confirmed
    assert body["losses"] == accepted["losses"]
    assert body["weights"] == accepted["weights"]

    # ---- 3b. 首批未完成即收尾：取回初始权重与空损失 -----------------------
    # 受理后立即收尾；若首批已抢先确认（机器太快），换种子重试，直到在
    # 「首批计算中」命中收尾。该语义在单测中另有确定性门控覆盖。
    early = None
    for attempt in range(8):
        status, fresh = _submit(base, big_payload(seed=900 + attempt), wait_free=True)
        assert status == 202
        rid = fresh["run_id"]
        status, candidate = _request("POST", f"{base}/train/background/{rid}/finalize")
        assert status == 200
        # 无论命中与否，都等线程退出，避免占用单例槽位
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            _, done = _request("GET", f"{base}/train/background/{rid}")
            if done["status"] == "finalized":
                break
            time.sleep(0.1)
        if candidate["completed_batches"] == 0:
            early = done
            break
    assert early is not None, "多次尝试均未赶上首批计算窗口"
    _print("6. 首批未完成时收尾（初始权重 + 空损失）", 200, early)
    assert early["completed_batches"] == 0 and early["losses"] == []
    assert len(early["weights"]) == 5

    # ---- 4. 并发限制与未知编号 --------------------------------------------
    status, body = _submit(base, big_payload(seed=55, n_batches=2), wait_free=True)
    _print("7. 终态后受理新任务（应成功顶替）", status, body, trim_weights=True)
    assert status == 202
    new_id = body["run_id"]
    # 新任务正在跑时再提交 -> 409
    status, conflict = _request("POST", f"{base}/train/background", small_payload())
    _print("8. 单实例同时只跑一项（409）", status, conflict, trim_weights=False)
    assert status == 409
    # 旧编号已被顶替 -> 404
    status, missing = _request("GET", f"{base}/train/background/{run_id}")
    _print("9. 旧编号失效（404）", status, missing, trim_weights=False)
    assert status == 404
    # 等新任务自然结束
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        _, body = _request("GET", f"{base}/train/background/{new_id}")
        if body["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)
    assert body["status"] == "completed"

    # ---- 5. 自然跑完与同步 /train 按位核对 --------------------------------
    payload = small_payload(seed=2026, n_batches=3)
    status, bg = _submit(base, payload, wait_free=True)
    assert status == 202
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        _, bg = _request("GET", f"{base}/train/background/{bg['run_id']}")
        if bg["status"] == "completed":
            break
        time.sleep(0.2)
    status, sync = _request("POST", f"{base}/train", {**payload, "mode": "full"})
    _print("10. 后台自然跑完", 200, bg)
    print("\n=== 11. 与同步 /train（full）按位核对 ===")
    print(json.dumps({
        "losses_equal": bg["losses"] == sync["losses"],
        "weights_equal": bg["weights"] == sync["final_weights"],
        "peak_bytes_equal": bg["peak_activation_bytes"] == sync["peak_activation_bytes"],
    }, ensure_ascii=False, indent=2))
    assert bg["losses"] == sync["losses"]
    assert bg["weights"] == sync["final_weights"]

    # 终态结果可按编号重复取回
    again_status, again = _request("GET", f"{base}/train/background/{bg['run_id']}")
    assert again_status == 200 and again == bg

    # ---- 6. 批次失败：保留最后一份完整结果并标明 failed -------------------
    bad = small_payload(seed=11, n_batches=3)
    bad["batches"][1]["x"] = [[0.0, 0.0, 0.0]]  # 维度与输入维度不一致
    status, failed = _submit(base, bad, wait_free=True)
    assert status == 202
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        _, failed = _request("GET", f"{base}/train/background/{failed['run_id']}")
        if failed["status"] == "failed":
            break
        time.sleep(0.2)
    _print("12. 批次失败（保留首批完整结果，标明 failed）", 200, failed)
    assert failed["failed"] is True and failed["error"]
    assert failed["completed_batches"] == 1 and len(failed["losses"]) == 1

    print("\n全部演示断言通过 ✔")


if __name__ == "__main__":
    main()
