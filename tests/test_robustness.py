"""Tests des perturbations et du script de robustesse (src/robustness.py)."""
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
from src import train  # noqa: E402
from src.robustness import _apply_truncation, _apply_typos, _make_derangement, run_robustness  # noqa: E402


def test_perturbation_helpers():
    texts = ["python pandas sklearn sql tensorflow nlp visualization"]
    assert _apply_typos(texts, 0.0, 42) == texts
    assert _apply_truncation(texts, 0.0) == texts
    trunc = _apply_truncation(texts, 0.5)[0].split()
    assert 1 <= len(trunc) < len(texts[0].split())
    typos = _apply_typos(texts, 0.3, 42)
    assert typos == _apply_typos(texts, 0.3, 42)
    perm = _make_derangement(10, 42)
    assert sorted(perm.tolist()) == list(range(10))
    assert all(perm[i] != i for i in range(10))


def test_robustness_smoke(params, tmp_path, monkeypatch):
    d = Path(params["paths"]["processed"])
    needed = [f"{s}.csv" for s in ("train", "val", "test")] + [
        f"emb_{s}.npy" for s in ("train", "val", "test")
    ] + ["text_pipeline.joblib"]
    if not all((d / name).exists() for name in needed):
        pytest.skip("lancer le pipeline (embed) avant le test de robustesse")

    p = deepcopy(params)
    p["paths"]["processed"] = str(d.resolve())
    p["paths"]["models"] = str(tmp_path / "models")
    p["paths"]["reports"] = str(tmp_path / "reports")
    p["mlflow"]["tracking_uri"] = (tmp_path / "mlruns").as_uri()
    cfg_path = tmp_path / "params_rob.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(p, f)
    monkeypatch.setenv("PARAMS", str(cfg_path))

    for name, mods, fus in [
        ("unimodal_text", "text", None),
        ("unimodal_struct", "struct", None),
        ("fusion_concat", "text,struct", "concat"),
        ("fusion_late", "text,struct", "late"),
        ("fusion_gmu", "text,struct", "gmu"),
    ]:
        cli = ["--smoke", "--run-name", name, "--modalities", mods]
        if fus:
            cli.extend(["--fusion", fus])
        train.main(cli)

    out_dir = tmp_path / "reports" / "task5" / "D"
    summary = run_robustness(
        params=p,
        models_root=Path(p["paths"]["models"]),
        best_dir="configs/best",
        out_dir=out_dir,
        seed=42,
        loco_seeds=(0,),
        skip_loco=False,
        smoke=True,
    )
    assert len(summary["inconsistency"]) == 3
    for fname in (
        "missing_modality.csv",
        "text_perturbations.csv",
        "struct_perturbations.csv",
        "inconsistency.csv",
        "loco_results.csv",
        "missing_text.png",
        "missing_struct.png",
        "text_typos.png",
        "text_truncation.png",
        "struct_noise.png",
        "struct_outliers.png",
        "loco_auc.png",
    ):
        assert (out_dir / fname).exists()
    loco_df = pd.read_csv(out_dir / "loco_results.csv")
    assert len(loco_df["held_out_category"].unique()) == 4
