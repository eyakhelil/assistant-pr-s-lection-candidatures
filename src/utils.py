"""Utilitaires communs : configuration, graines, logs, statistiques par étape."""
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml


def load_params(path=None):
    path = path or os.environ.get("PARAMS", "configs/params.yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name):
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format='{"time":"%(asctime)s","stage":"%(name)s","msg":"%(message)s"}')
    return logging.getLogger(name)


def paths(p):
    return {k: Path(v) for k, v in p["paths"].items()}


def write_stats(p, stage, stats):
    out = Path(p["paths"]["reports"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"stats_{stage}.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, default=str)


def fail(log, errors):
    """Arrête le pipeline (code 1) si un contrôle critique échoue."""
    if errors:
        for e in errors:
            log.error("CONTROLE ECHOUE : %s", e)
        sys.exit(1)
