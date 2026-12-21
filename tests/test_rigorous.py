"""Tests de l'évaluation rigoureuse (src/evaluation/rigorous.py)."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
from src import train  # noqa: E402
from src.evaluation.rigorous import (  # noqa: E402
    expected_calibration_error,
    holm_correction,
    mcnemar_test,
    run_rigorous_evaluation,
    stratified_bootstrap_ci,
    wilcoxon_auc_test,
)


def test_statistical_helpers():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p_a = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    p_b = np.array([0.6, 0.7, 0.2, 0.3, 0.4, 0.7, 0.8, 0.9])

    mc = mcnemar_test(y, p_a, p_b, threshold=0.5)
    assert mc["n10"] == 3 and mc["n01"] == 0
    assert 0.0 <= mc["p_value"] <= 1.0

    wx = wilcoxon_auc_test([0.90, 0.91, 0.92, 0.93, 0.94], [0.85, 0.86, 0.87, 0.88, 0.89])
    assert 0.0 <= wx["p_value"] <= 0.1

    adj = holm_correction([0.01, 0.04])
    assert adj == pytest.approx([0.02, 0.04])

    ci = stratified_bootstrap_ci(y, np.vstack([p_a, p_a]), threshold=0.5, n_bootstrap=100, seed=42)
    assert ci["auc"][0] <= 1.0 and ci["auc"][1] >= ci["auc"][0]

    ece, _, _, counts = expected_calibration_error(y, p_a, n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert sum(counts) == len(y)


def test_rigorous_end_to_end_smoke(params, tmp_path, monkeypatch):
    d = Path(params["paths"]["processed"])
    needed = [f"{s}.csv" for s in ("train", "val", "test")] + [
        f"emb_{s}.npy" for s in ("train", "val", "test")
    ]
    if not all((d / name).exists() for name in needed):
        pytest.skip("lancer le pipeline avant le test d'évaluation rigoureuse")

    p = deepcopy(params)
    p["paths"]["processed"] = str(d.resolve())
    p["paths"]["models"] = str(tmp_path / "models")
    p["paths"]["reports"] = str(tmp_path / "reports")
    p["mlflow"]["tracking_uri"] = (tmp_path / "mlruns").as_uri()
    cfg_path = tmp_path / "params_rig.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(p, f)
    monkeypatch.setenv("PARAMS", str(cfg_path))

    # Entraîne rapidement un unimodal texte, un unimodal struct et deux fusions (concat + gmu).
    for name, mods, fus in [
        ("unimodal_text", "text", None),
        ("unimodal_struct", "struct", None),
        ("fusion_concat", "text,struct", "concat"),
        ("fusion_gmu", "text,struct", "gmu"),
    ]:
        cli = ["--smoke", "--run-name", name, "--modalities", mods]
        if fus:
            cli.extend(["--fusion", fus])
        train.main(cli)

    out_dir = tmp_path / "reports" / "task5" / "A"
    preds_dir = tmp_path / "reports" / "preds"
    summary = run_rigorous_evaluation(
        params=p,
        models_root=Path(p["paths"]["models"]),
        model_names=["unimodal_text", "unimodal_struct", "fusion_concat", "fusion_gmu"],
        n_bootstrap=50,
        out_dir=out_dir,
        preds_dir=preds_dir,
    )

    assert "logreg_struct" in summary["models"]
    assert (preds_dir / "logreg_struct.npy").exists()
    assert (preds_dir / "fusion_gmu_seed0.npy").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "metrics_summary.csv").exists()
    assert (out_dir / "per_class_metrics.csv").exists()
    assert (out_dir / "stat_tests.csv").exists()
    assert (out_dir / "subgroups.csv").exists()
    assert (out_dir / "error_analysis.csv").exists()
    for plot_name in ("confusion_matrices.png", "roc_curves.png", "pr_curves.png", "reliability_diagram.png"):
        assert (out_dir / "plots" / plot_name).exists()

    sub_df = pd.read_csv(out_dir / "subgroups.csv")
    assert set(["gender", "category", "degree_level", "has_test"]).issubset(set(sub_df["Attribut"]))
