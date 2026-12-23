"""Lance les 5 configurations (2 unimodales + 3 fusions) puis l'évaluation finale."""
import argparse
from pathlib import Path

from src import evaluate, train

EXPERIMENTS = [
    ("unimodal_text", "text", None),
    ("unimodal_struct", "struct", None),
    ("fusion_concat", "text,struct", "concat"),
    ("fusion_late", "text,struct", "late"),
    ("fusion_gmu", "text,struct", "gmu"),
]


def parse_args(argv=None):
    """Analyse les arguments CLI de run_all."""
    parser = argparse.ArgumentParser(description="Exécution complète train + evaluate (projet6)")
    parser.add_argument("--model-config", default="configs/model.yaml", help="Chemin vers model.yaml")
    parser.add_argument(
        "--best-dir",
        default=None,
        help="Dossier optionnel des configs optimisées (ex: configs/best)",
    )
    parser.add_argument("--smoke", action="store_true", help="Mode fumée (1 époque, 1 graine)")
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Entraîne les 5 modèles sans lancer l'évaluation (utile pour l'étape train DVC)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Enchaîne l'entraînement des 5 configurations puis leur évaluation sur test."""
    args = parse_args(argv)
    names = []
    for run_name, modalities, fusion in EXPERIMENTS:
        cfg_path = args.model_config
        if args.best_dir:
            candidate = Path(args.best_dir) / f"{run_name}.yaml"
            if candidate.exists():
                cfg_path = str(candidate)
        cli_args = [
            "--model-config",
            cfg_path,
            "--run-name",
            run_name,
            "--modalities",
            modalities,
        ]
        if fusion is not None:
            cli_args.extend(["--fusion", fusion])
        if args.smoke:
            cli_args.append("--smoke")
        train.main(cli_args)
        names.append(run_name)

    if not args.train_only:
        evaluate.main(["--models", ",".join(names)])


if __name__ == "__main__":
    main()
