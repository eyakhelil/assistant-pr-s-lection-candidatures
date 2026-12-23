"""Tests de l'étude d'ablation (src/ablation.py) et de drop_cols dans dataset.py."""
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
from src import train  # noqa: E402
from src.ablation import FROZEN_NOTE, build_ablation_specs, run_ablation_study  # noqa: E402
from src.data import MultimodalDataset  # noqa: E402


def test_drop_skill_match_in_dataset(params):
    d = Path(params["paths"]["processed"])
    if not ((d / "train.csv").exists() and (d / "emb_train.npy").exists()):
        pytest.skip("lancer le pipeline avant le test drop_cols")
    p = deepcopy(params)
    p["structured"]["drop_cols"] = ["skill_match"]
    ds = MultimodalDataset("train", params=p, train=True, seed=0)
    item = ds[0]
    assert item["inputs"]["struct"].shape == (4,)
    assert ds.struct_cols == ["years_experience", "degree_idx", "test_filled", "has_test"]


def test_ablation_specs_single_change(params):
    with open("configs/model.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["fusion"]["name"] = "late"
    specs = build_ablation_specs("fusion_late", cfg, params)
    labels = [s[1] for s in specs]
    assert labels == [
        "complet (fusion_late)",
        "sans texte",
        "sans structuré",
        "fusion -> concat",
        "fusion -> GMU",
        "modality_dropout=0",
        "aux_loss_weight=0",
        "sans augmentation",
        "sans skill_match",
    ]


def test_ablation_end_to_end_smoke(params, tmp_path, monkeypatch):
    d = Path(params["paths"]["processed"])
    needed = [f"{s}.csv" for s in ("train", "val", "test")] + [
        f"emb_{s}.npy" for s in ("train", "val", "test")
    ]
    if not all((d / name).exists() for name in needed):
        pytest.skip("lancer le pipeline avant le test d'ablation")

    p = deepcopy(params)
    p["paths"]["processed"] = str(d.resolve())
    p["paths"]["models"] = str(tmp_path / "models")
    p["paths"]["reports"] = str(tmp_path / "reports")
    p["mlflow"]["tracking_uri"] = (tmp_path / "mlruns").as_uri()
    cfg_path = tmp_path / "params_abl.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(p, f)
    monkeypatch.setenv("PARAMS", str(cfg_path))

    best_dir = tmp_path / "best"
    best_dir.mkdir()
    with open("configs/model.yaml", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["fusion"]["name"] = "late"
    with open(best_dir / "fusion_late.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(base_cfg, f)

    train.main(["--smoke", "--model-config", str(best_dir / "fusion_late.yaml"), "--run-name", "fusion_late"])

    out_dir = tmp_path / "reports" / "task5" / "C"
    summary = run_ablation_study(
        params=p,
        models_root=Path(p["paths"]["models"]),
        best_dir=best_dir,
        ablation_dir=tmp_path / "ablation_ckpts",
        out_dir=out_dir,
        smoke=True,
    )
    assert summary["base_fusion_val"] == "fusion_late"
    assert summary["note"] == FROZEN_NOTE
    df = pd.read_csv(out_dir / "ablation_table.csv")
    assert list(df.columns) == [
        "configuration",
        "AUC moy ± é.-t.",
        "écart vs complet",
        "p-value Wilcoxon",
        "p-value Holm",
    ]
    assert len(df) == 9
    md_text = (out_dir / "ablation_table.md").read_text(encoding="utf-8")
    assert FROZEN_NOTE in md_text
