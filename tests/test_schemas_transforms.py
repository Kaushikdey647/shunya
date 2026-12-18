"""Round-trip for shared schema transforms (no API, no DB)."""

from shunya.schemas import FinStratConfig, merge_finstrat_runtime_dict


def test_merge_finstrat_runtime_dict() -> None:
    stored = {"neutralization": "group", "decay": 0.1}
    out = merge_finstrat_runtime_dict(stored, None)
    assert out["neutralization"] == "sector"
    out2 = merge_finstrat_runtime_dict(stored, FinStratConfig(decay=0.2))
    assert out2["decay"] == 0.2
    assert out2["neutralization"] == "sector"
