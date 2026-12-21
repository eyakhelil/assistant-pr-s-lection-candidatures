"""Tests de l'optimisation Optuna (src/optimize.py) et du callback de train_seed."""
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
optuna = pytest.importorskip("optuna")
from src.evaluation.rigorous import fit_logreg_struct_baseline  # noqa: E402
from src.optimize import optimize_model  # noqa: E402
from src.train import train_seed  # noqa: E402


def test_train_seed_callback_and_custom_dir(params, tmp_path):
    d = Path(params["paths"]["processed"])
    needed = [f"{s}.csv" for s in ("train", "val")] + [f"emb_{s}.npy" for s in ("train", "val")]
    if not all((d / name).exists() for name in needed):
        pytest.skip("lancer le pipeline avant le test de callback")

    with open("configs/model.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    p = deepcopy(params)
    p["paths"]["models"] = str(tmp_path / "models_default")
    optuna_dir = tmp_path / "optuna_ckpts"

    seen = []

    def cb(epoch, val_auc, val_loss):
        seen.append((epoch, val_auc, val_loss))

    res = train_seed(
        cfg=cfg,
        params=p,
        model_config_path="configs/model.yaml",
        model_name="unimodal_struct",
        seed=0,
        smoke=True,
        models_dir=optuna_dir,
        epoch_callback=cb,
        log_mlflow=False,
    )
    assert len(seen) == 1
    assert Path(res["ckpt_path"]).parent == optuna_dir / "unimodal_struct"
    assert not (tmp_path / "models_default").exists()


def test_optimize_model_resumable_and_exports(params, tmp_path):
    d = Path(params["paths"]["processed"])
    needed = [f"{s}.csv" for s in ("train", "val")] + [f"emb_{s}.npy" for s in ("train", "val")]
    if not all((d / name).exists() for name in needed):
        pytest.skip("lancer le pipeline avant le test Optuna")

    with open("configs/model.yaml", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["train"]["epochs"] = 2
    base_cfg["train"]["patience"] = 2

    p = deepcopy(params)
    p["mlflow"]["tracking_uri"] = (tmp_path / "mlruns").as_uri()
    storage = f"sqlite:///{(tmp_path / 'optuna.db').as_posix()}"
    ckpts_dir = tmp_path / "optuna_ckpts"
    best_dir = tmp_path / "best"
    plots_dir = tmp_path / "plots"

    # Premier essai puis reprise vers 2 essais au total.
    s1 = optimize_model(
        model_name="unimodal_struct",
        base_cfg=base_cfg,
        params=p,
        model_config_path="configs/model.yaml",
        n_trials=1,
        storage=storage,
        ckpts_dir=ckpts_dir,
        best_dir=best_dir,
        plots_dir=plots_dir,
        seed=42,
    )
    assert s1["n_trials_total"] == 1

    s2 = optimize_model(
        model_name="unimodal_struct",
        base_cfg=base_cfg,
        params=p,
        model_config_path="configs/model.yaml",
        n_trials=2,
        storage=storage,
        ckpts_dir=ckpts_dir,
        best_dir=best_dir,
        plots_dir=plots_dir,
        seed=42,
    )
    assert s2["n_trials_total"] == 2
    assert "lr_fusion" not in s2["best_params"]
    assert "modality_dropout" not in s2["best_params"]

    best_yaml = best_dir / "unimodal_struct.yaml"
    assert best_yaml.exists()
    loaded = yaml.safe_load(best_yaml.read_text(encoding="utf-8"))
    assert loaded["train"]["lr_fusion"] == loaded["train"]["lr"]
    assert loaded["train"]["seeds"] == base_cfg["train"]["seeds"]
    assert (plots_dir / "unimodal_struct_history.png").exists()
    assert (plots_dir / "unimodal_struct_slice.png").exists()
    assert (plots_dir / "unimodal_struct_importance.png").exists()


def test_optimize_logreg_struct_and_load_c(params, tmp_path):
    d = Path(params["paths"]["processed"])
    if not ((d / "train.csv").exists() and (d / "val.csv").exists() and (d / "test.csv").exists()):
        pytest.skip("lancer le pipeline avant le test logreg_struct")

    p = deepcopy(params)
    p["mlflow"]["tracking_uri"] = (tmp_path / "mlruns").as_uri()
    storage = f"sqlite:///{(tmp_path / 'optuna_lr.db').as_posix()}"
    best_dir = tmp_path / "best"
    plots_dir = tmp_path / "plots"

    s = optimize_model(
        model_name="logreg_struct",
        base_cfg={},
        params=p,
        model_config_path="configs/model.yaml",
        n_trials=3,
        storage=storage,
        best_dir=best_dir,
        plots_dir=plots_dir,
        seed=42,
    )
    assert s["n_trials_total"] == 3
    best_yaml = best_dir / "logreg_struct.yaml"
    assert best_yaml.exists()
    loaded = yaml.safe_load(best_yaml.read_text(encoding="utf-8"))
    assert "C" in loaded

    _, clf = fit_logreg_struct_baseline(p, logreg_config_path=best_yaml)
    assert clf.C == pytest.approx(float(loaded["C"]))
