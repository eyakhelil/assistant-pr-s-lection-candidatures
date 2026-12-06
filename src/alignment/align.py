"""Appariement texte <-> structuré par candidate_id (jointure interne + suivi des orphelins)."""
import pandas as pd

from src.utils import fail, get_logger, load_params, paths, set_seed, write_stats

if __name__ == "__main__":
    p = load_params()
    log = get_logger("align")
    set_seed(p["seed"])
    P = paths(p)
    txt = pd.read_csv(P["interim"] / "resumes_clean.csv")[["candidate_id", "text", "source"]]
    st = pd.read_csv(P["interim"] / "structured.csv")
    orph_t = set(txt.candidate_id) - set(st.candidate_id)
    orph_s = set(st.candidate_id) - set(txt.candidate_id)
    fail(log, [f"{len(orph_t)} textes / {len(orph_s)} lignes structurées sans correspondance"]
         if orph_t or orph_s else [])
    df = txt.merge(st, on="candidate_id", how="inner", validate="one_to_one")
    df.to_csv(P["interim"] / "aligned.csv", index=False)
    log.info("%d échantillons alignés", len(df))
    write_stats(p, "align", {"rows": len(df), "orphans_text": len(orph_t), "orphans_structured": len(orph_s)})
