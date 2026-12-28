"""Validation finale : schéma, qualité, cohérence inter-modalités, fuite, PII, équité descriptive."""
import pandas as pd

from src.utils import fail, get_logger, load_params, paths, write_stats
from src.validation import checks as c

if __name__ == "__main__":
    p = load_params()
    log = get_logger("validate_final")
    P = paths(p)
    sp = {k: pd.read_csv(P["processed"] / f"{k}.csv") for k in ("train", "val", "test")}
    q = p["quality"]
    errs = []
    for name, df in sp.items():
        errs += [f"[{name}] {e}" for e in
                 c.check_schema(df, c.final_schema(p))
                 + c.check_missing(df, ["text", "years_experience", "test_score"], q["max_missing_rate"])
                 + c.check_duplicates(df, q["max_duplicate_rate"])
                 + c.check_consistency(df, q["years_tolerance"]) + c.check_pii(df)]
    errs += c.check_leakage(sp["train"], sp["val"], sp["test"])
    fail(log, errs)
    stats = {k: {"rows": len(v), "positive_rate": round(v.label.mean(), 3),
                 "gender": v.gender.value_counts(normalize=True).round(3).to_dict(),
                 "category": v.category.value_counts(normalize=True).round(3).to_dict()}
             for k, v in sp.items()}
    write_stats(p, "validate_final", {"status": "ok", "splits": stats})
    log.info("validation finale OK")
