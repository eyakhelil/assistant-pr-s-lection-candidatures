"""Interface Streamlit minimale qui appelle l'API Tâche 6."""
import json
import os
from pathlib import Path

import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Projet 6 — Démonstration", page_icon="🧭")
st.title("Démonstration du modèle de présélection")
st.warning("Prototype pédagogique sur données synthétiques. Non validé pour une décision réelle d'embauche.")
st.caption("Le modèle final utilise les variables structurées. Le texte est accepté, mais ignoré pour la prédiction.")

with st.form("candidate"):
    text = st.text_area("Texte du profil (facultatif; ignoré par le modèle final)", max_chars=20_000)
    years = st.number_input("Années d'expérience", min_value=0.0, max_value=50.0, value=5.0, step=1.0)
    degree = st.selectbox("Diplôme", ["none", "bachelor", "master", "phd"])
    has_test = st.checkbox("Un score de test est disponible", value=True)
    score = st.number_input("Score de test (0–100)", min_value=0.0, max_value=100.0, value=75.0) if has_test else None
    skills = st.number_input("Compétences correspondantes (0–8)", min_value=0, max_value=8, value=4, step=1)
    submitted = st.form_submit_button("Évaluer")

if submitted:
    payload = {"text": text or None, "structured": {
        "years_experience": years, "degree_level": degree,
        "test_score": score, "skill_match": skills}}
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
        response.raise_for_status()
        result = response.json()
        st.subheader(f"Prédiction : {result['prediction']}")
        st.metric("Confiance", f"{result['confidence']:.1%}")
        st.write(f"Modalités utilisées : {', '.join(result['modalities_used'])}")
        st.write(f"Modalités ignorées : {', '.join(result['modalities_ignored'])}")
        st.write(f"Version du modèle : {result['model_version']} · latence {result['latency_ms']:.2f} ms")
    except requests.RequestException as exc:
        st.error(f"API inaccessible ou erreur de validation : {exc}")

with st.expander("Informations du modèle"):
    try:
        info = requests.get(f"{API_URL}/model-info", timeout=5)
        info.raise_for_status()
        st.json(info.json())
    except requests.RequestException:
        st.info("Démarre d'abord l'API FastAPI.")

with st.expander("Surveillance de dérive"):
    try:
        monitoring = requests.get(f"{API_URL}/monitoring", timeout=5)
        monitoring.raise_for_status()
        snapshot = monitoring.json()
        st.write(f"État : **{snapshot['status']}** · échantillons : {snapshot['samples']}")
        if snapshot.get("alerts"):
            st.error("Alertes : " + ", ".join(snapshot["alerts"]))
        elif snapshot["status"] == "insufficient_data":
            st.info(f"Il faut au moins {snapshot['minimum_samples']} prédictions dans la fenêtre.")
        st.json(snapshot)
    except requests.RequestException:
        st.info("Surveillance disponible quand l'API est lancée.")

st.header("Graphiques et résultats")
metrics_path = Path("reports/task5_f/final_metrics.json")
if not metrics_path.exists():
    st.warning("Les graphiques sont indisponibles : le fichier des métriques finales est absent.")
else:
    with metrics_path.open(encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)

    performance_tab, robustness_tab, figures_tab = st.tabs(
        ["Performances", "Robustesse", "Graphiques du rapport"]
    )

    with performance_tab:
        st.caption("AUC de validation utilisées pour comparer les modèles. Le jeu de test n'a pas servi à la sélection.")
        st.bar_chart(metrics["validation_auc_leaderboard"], y_label="AUC validation")
        col_auc, col_size = st.columns(2)
        col_auc.metric("AUC test moyenne (3 graines)", f"{metrics['test_auc_phase_d_mean_3_seeds']:.3f}")
        col_size.metric("Taille du checkpoint", f"{metrics['checkpoint_size_kib']:.1f} KiB")
        st.subheader("Latence CPU")
        latency_rows = {
            "Batch 1 — p50": metrics["latency"]["1"]["p50_ms_per_batch"],
            "Batch 1 — p95": metrics["latency"]["1"]["p95_ms_per_batch"],
            "Batch 32 — p50 par exemple": metrics["latency"]["32"]["p50_ms_per_example"],
            "Batch 32 — p95 par exemple": metrics["latency"]["32"]["p95_ms_per_example"],
        }
        st.bar_chart(latency_rows, y_label="ms")

    with robustness_tab:
        st.caption("AUC observées dans les scénarios de robustesse enregistrés pour le modèle final.")
        st.bar_chart(metrics["robustness_auc"], y_label="AUC")

    with figures_tab:
        figure_paths = [
            ("Courbes d'apprentissage", Path("reports/plots/learning_curves.png")),
            ("Matrice de confusion GMU", Path("reports/plots/confusion_gmu.png")),
            ("Ablation du masquage", Path("reports/plots/ablation_masking.png")),
            ("Attributions XAI", Path("reports/task5_e/plots/attributions.png")),
        ]
        available = [(caption, path) for caption, path in figure_paths if path.exists()]
        if available:
            for caption, path in available:
                st.image(str(path), caption=caption, use_container_width=True)
        else:
            st.info("Aucune image de rapport n'a été trouvée dans le conteneur.")
