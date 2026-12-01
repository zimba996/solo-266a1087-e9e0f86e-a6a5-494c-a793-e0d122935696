"""FastAPI 端到端测试。"""

import numpy as np
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _payload(seed=42, mode="full", keep_layers=None, n_batches=3):
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(n_batches):
        batches.append({
            "x": rng.normal(size=(8, 10)).tolist(),
            "y": rng.integers(0, 4, size=8).tolist(),
        })
    payload = {"seed": seed, "batches": batches, "mode": mode,
               "hidden_sizes": [16, 16, 16, 16], "keep_prob": 0.5,
               "learning_rate": 0.01}
    if keep_layers is not None:
        payload["keep_layers"] = keep_layers
    return payload


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_train_full_endpoint():
    resp = client.post("/train", json=_payload(mode="full"))
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["losses"]) == 3
    assert len(body["final_weights"]) == 5
    assert body["recompute_count"] == 0
    assert body["peak_activation_bytes"] > 0


def test_train_checkpoint_endpoint():
    resp = client.post("/train", json=_payload(mode="checkpoint", keep_layers=[2]))
    assert resp.status_code == 200
    body = resp.json()
    assert body["recompute_count"] == 3 * 4  # 3 批，每批重算 4 个未留存层


def test_compare_endpoint_reports_equality_and_savings():
    resp = client.post("/train/compare", json={
        **{k: v for k, v in _payload().items() if k != "mode"},
        "keep_layers": [2],
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["losses_bitwise_equal"] is True
    assert body["weights_bitwise_equal"] is True
    assert body["peak_bytes_saved"] > 0
    assert body["extra_recomputations"] == 3 * 4


def test_validation_error_returns_400():
    bad = _payload(mode="checkpoint", keep_layers=[99])
    resp = client.post("/train", json=bad)
    assert resp.status_code == 400
