"""Validation des données brutes (bloque le pipeline si critique)."""
import pandas as pd

from src.utils import fail, get_logger, load_params, paths, write_stats
from src.validation import checks as c

if __name__ == "__main__":
    p = load_params()
    log = get_logger("validate_raw")
    df = pd.read_csv(paths(p)["interim"] / "resumes_raw.csv")
    errs = c.check_schema(df, c.raw_schema(p)) + c.check_pii(df)
    errs += c.check_missing(df, ["text", "category"], 0.0)
    fail(log, errs)
    write_stats(p, "validate_raw", {"rows": len(df), "status": "ok"})
    log.info("validation brute OK")
