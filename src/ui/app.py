"""FR-34 : interface Streamlit avec citations dépliables et boutons de feedback."""
import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="notices-rag", layout="centered")
st.title("notices-rag — Assistant sur les notices de médicaments")
st.caption(
    "Information fondée sur des notices publiques openFDA ; "
    "elle ne constitue pas un avis médical ni pharmaceutique."
)

strategy = st.selectbox("Stratégie de découpage", ["section", "hierarchical", "fixed"], index=0)
question = st.text_area(
    "Votre question",
    placeholder="Ex. : Quelles sont les contre-indications de la metformine ?",
)

if st.button("Poser la question", type="primary") and question.strip():
    with st.spinner("Recherche et vérification des sources..."):
        resp = httpx.post(
            f"{API_URL}/ask",
            json={"question": question.strip(), "strategy": strategy},
            timeout=60,
        )
        resp.raise_for_status()
        st.session_state["last_result"] = resp.json()

result = st.session_state.get("last_result")
if result:
    st.subheader("Réponse")
    if result.get("refused"):
        st.warning(result["answer"])
    else:
        st.write(result["answer"])

    st.info(result["disclaimer"])

    citations = result.get("citations", [])
    if citations:
        st.subheader("Sources citées")
        for idx, cit in enumerate(citations, start=1):
            title = f"[{idx}] {cit['chunk_id']} — {cit.get('principe_actif', '')} ({cit.get('section', '')})"
            with st.expander(title):
                st.write(cit["text"])

    with st.expander("Trace de l'agent"):
        st.json({"trace_id": result["trace_id"], "steps": result.get("steps", [])})

    st.subheader("Cette réponse vous a-t-elle aidé ?")
    comment = st.text_input("Commentaire optionnel (anonyme)", key="fb_comment")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("👍 Utile"):
            httpx.post(
                f"{API_URL}/feedback",
                json={"trace_id": result["trace_id"], "rating": 1, "comment": comment or None},
                timeout=10,
            )
            st.success("Merci pour votre retour !")
    with col2:
        if st.button("👎 À améliorer"):
            httpx.post(
                f"{API_URL}/feedback",
                json={"trace_id": result["trace_id"], "rating": -1, "comment": comment or None},
                timeout=10,
            )
            st.success("Retour enregistré pour l'amélioration continue.")
