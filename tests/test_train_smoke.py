"""Tests de fumée pour l'entraînement (--smoke), l'évaluation et le suivi."""
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
from src import evaluate, train  # noqa: E402
from src.tracking import get_dvc_lock_hash, get_git_hash  # noqa: E402


@pytest.fixture(scope="module")
def temp_params(params, tmp_path_factory):
    """Prépare des chemins temporaires pour ne pas polluer models/, reports/ ni mlruns/."""
    d = Path(params["paths"]["processed"])
    needed = [f"{s}.csv" for s in ("train", "val", "test")] + [
        f"emb_{s}.npy" for s in ("train", "val", "test")
    ]
    if not all((d / name).exists() for name in needed):
        pytest.skip("lancer le pipeline avant le test de fumée (make ci / dvc repro)")

    root = tmp_path_factory.mktemp("smoke_run")
    p = deepcopy(params)
    p["paths"]["processed"] = str(d.resolve())
    p["paths"]["models"] = str(root / "models")
    p["paths"]["reports"] = str(root / "reports")
    p["mlflow"]["tracking_uri"] = (root / "mlruns").as_uri()
    cfg_path = root / "params_smoke.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(p, f)
    return cfg_path, p, root


def test_tracking_helpers(tmp_path):
    h = get_git_hash()
    assert isinstance(h, str) and len(h) > 0
    missing = get_dvc_lock_hash(tmp_path / "absent.lock")
    assert missing == "none"
    lock_file = tmp_path / "dvc.lock"
    lock_file.write_text("stages: {}", encoding="utf-8")
    assert len(get_dvc_lock_hash(lock_file)) == 64


def test_train_smoke_and_evaluate(temp_params, monkeypatch):
    cfg_path, p, root = temp_params
    monkeypatch.setenv("PARAMS", str(cfg_path))

    res = train.main(["--smoke", "--run-name", "smoke_gmu"])
    assert len(res) == 1
    ckpt = Path(res[0]["ckpt_path"])
    assert ckpt.exists()
    assert 0.0 <= res[0]["val_auc_no_text"] <= 1.0
    assert 0.0 <= res[0]["val_auc_no_struct"] <= 1.0

    summary = evaluate.main(["--models-dir", p["paths"]["models"]])
    assert "smoke_gmu" in summary
    reports_dir = root / "reports"
    assert (reports_dir / "metrics.json").exists()
    table_path = reports_dir / "results_table.csv"
    assert table_path.exists()
    df = pd.read_csv(table_path)
    assert list(df.columns) == [
        "Modèle",
        "Modalités",
        "AUC",
        "F1 macro",
        "Nb paramètres",
        "Temps/époque",
        "AUC text masqué",
        "AUC struct masqué",
    ]
    plots = list((reports_dir / "plots").glob("cm_smoke_gmu_seed*.png"))
    assert len(plots) == 1
