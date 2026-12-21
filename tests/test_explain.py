"""Tests d'explicabilité (src/explain.py)."""
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
captum = pytest.importorskip("captum")
from src import train  # noqa: E402
from src.explain import run_explain  # noqa: E402


def test_explain_smoke(params, tmp_path, monkeypatch):
    d = Path(params["paths"]["processed"])
    needed = [f"{s}.csv" for s in ("train", "val", "test")] + [
        f"emb_{s}.npy" for s in ("train", "val", "test")
    ] + ["text_pipeline.joblib"]
    if not all((d / name).exists() for name in needed):
        pytest.skip("lancer le pipeline avant le test d'explicabilité")

    p = deepcopy(params)
    p["paths"]["processed"] = str(d.resolve())
    p["paths"]["models"] = str(tmp_path / "models")
    p["paths"]["reports"] = str(tmp_path / "reports")
    p["mlflow"]["tracking_uri"] = (tmp_path / "mlruns").as_uri()
    cfg_path = tmp_path / "params_exp.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(p, f)
    monkeypatch.setenv("PARAMS", str(cfg_path))

    train.main(["--smoke", "--run-name", "fusion_late", "--fusion", "late"])

    out_dir = tmp_path / "reports" / "task5" / "E"
    summary = run_explain(
        params=p,
        models_root=Path(p["paths"]["models"]),
        out_dir=out_dir,
        seed=42,
        smoke=True,
    )
    assert summary["best_fusion_val"] == "fusion_late"
    for fname in (
        "shapley_per_example.csv",
        "shapley_summary.csv",
        "shapley_summary.png",
        "emap_summary.json",
        "emap_comparison.png",
        "struct_importance.csv",
        "struct_importance.png",
        "faithfulness_struct.csv",
        "faithfulness_struct.png",
        "faithfulness_text.csv",
        "faithfulness_text.png",
        "sanity_check.json",
        "gallery.html",
        "gallery.png",
        "explain_summary.json",
    ):
        assert (out_dir / fname).exists(), f"fichier manquant : {fname}"
