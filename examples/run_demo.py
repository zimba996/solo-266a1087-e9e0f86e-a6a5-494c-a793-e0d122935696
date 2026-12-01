"""命令行试跑示例：生成随机批次，分别调用 full / checkpoint 并打印对比。

用法：
    python examples/run_demo.py            # 直接请求本机已启动的 API
    python examples/run_demo.py --local    # 不走 HTTP，直接调用引擎
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# 允许从仓库根目录直接运行：python examples/run_demo.py --local
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def build_payload(seed: int = 42, n_batches: int = 4) -> dict:
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(n_batches):
        batches.append({
            "x": rng.normal(size=(16, 12)).tolist(),
            "y": rng.integers(0, 5, size=16).tolist(),
        })
    return {
        "seed": seed,
        "batches": batches,
        "hidden_sizes": [32, 32, 32, 32],
        "num_classes": 5,
        "keep_prob": 0.5,
        "learning_rate": 0.05,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="直接调用引擎，不走 HTTP")
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()

    payload = build_payload()

    if args.local:
        from app.model import train

        engine_batches = [
            {"x": np.asarray(b["x"]), "y": np.asarray(b["y"])}
            for b in payload["batches"]
        ]
        common = {k: v for k, v in payload.items() if k != "batches"}
        full = train(batches=engine_batches, mode="full", keep_layers=None, **common)
        ckpt = train(batches=engine_batches, mode="checkpoint", keep_layers=[2], **common)
        report = {
            "full": {"peak": full.peak_bytes, "recompute": full.recompute_count},
            "checkpoint": {"peak": ckpt.peak_bytes, "recompute": ckpt.recompute_count},
            "losses_equal": np.array_equal(
                np.asarray(full.losses), np.asarray(ckpt.losses)
            ),
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    import httpx

    with httpx.Client(base_url=args.url, timeout=30) as http:
        compare_payload = {k: v for k, v in payload.items() if k != "mode"}
        compare_payload["keep_layers"] = [2]
        resp = http.post("/train/compare", json=compare_payload)
        resp.raise_for_status()
        body = resp.json()

    print(json.dumps({
        "keep_layers": body["keep_layers"],
        "full_peak_bytes": body["full"]["peak_activation_bytes"],
        "checkpoint_peak_bytes": body["checkpoint"]["peak_activation_bytes"],
        "peak_bytes_saved": body["peak_bytes_saved"],
        "full_recompute": body["full"]["recompute_count"],
        "checkpoint_recompute": body["checkpoint"]["recompute_count"],
        "extra_recomputations": body["extra_recomputations"],
        "losses_bitwise_equal": body["losses_bitwise_equal"],
        "weights_bitwise_equal": body["weights_bitwise_equal"],
        "losses_full": body["full"]["losses"],
        "losses_checkpoint": body["checkpoint"]["losses"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
