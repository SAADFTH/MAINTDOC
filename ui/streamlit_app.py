"""Interface Streamlit : chargement du PDF, photo optionnelle, chat avec sources.
Lancer depuis la racine : streamlit run ui/streamlit_app.py"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from rag.agent import ask, build_agent
from rag.config import QUERIES_DIR, UPLOADS_DIR
from rag.db import list_documents
from rag.ingest import ingest_pdf

st.set_page_config(page_title="MaintiDoc", page_icon="🛠️", layout="wide")


@st.cache_resource(show_spinner="Chargement de l'agent…")
def get_agent():
    return build_agent()


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []


def show_sources(sources: list[dict]):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            label = f"{s['filename']} · p.{s['page']} · {s['kind']} · score {s['score']:.2f}"
            path = s.get("image_path")
            if path and Path(path).exists():
                st.image(path, caption=label, width=380)
                if s.get("content"):
                    st.caption(s["content"][:300])
            else:
                st.markdown(f"**{label}**")
                st.text(s["content"][:500])


# ---------------- Barre latérale ----------------
with st.sidebar:
    st.title("🛠️ MaintiDoc")
    st.subheader("1. Document")
    pdf = st.file_uploader("Charger un PDF", type="pdf")
    force = st.checkbox("Forcer la réindexation")
    if pdf and st.button("Indexer", type="primary"):
        path = UPLOADS_DIR / pdf.name
        path.write_bytes(pdf.getvalue())
        with st.status("Indexation en cours…", expanded=True) as status:
            res = ingest_pdf(path, force=force, progress=lambda m: status.write(m))
            status.update(label=f"Indexation : {res['status']}", state="complete")

    docs = list_documents() if st.checkbox("Voir les documents indexés", value=True) else []
    for d in docs:
        st.caption(f"📄 {d['filename']} — {d['pages']} p., {d['chunks']} fragments, {d['images']} images")

    st.subheader("2. Photo (facultatif)")
    photo = st.file_uploader("Photo du panneau / de la pièce", type=["png", "jpg", "jpeg"])
    photo_path = None
    if photo:
        photo_path = QUERIES_DIR / f"{uuid.uuid4().hex[:8]}_{photo.name}"
        photo_path.write_bytes(photo.getvalue())
        st.image(photo, use_container_width=True)

    if st.button("Nouvelle conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

# ---------------- Chat ----------------
st.header("Assistant documentaire de maintenance")
st.caption("Réponses sourcées à partir de vos documents. Aucun équipement n'est piloté ; "
           "toute intervention doit être validée par un technicien habilité.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_sources(m.get("sources", []))
        if m.get("trace"):
            with st.expander("Raisonnement de l'agent (appels d'outils)"):
                st.json(m["trace"])

if question := st.chat_input("Posez votre question technique…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Recherche et raisonnement…"):
            r = ask(get_agent(), question, str(photo_path) if photo_path else None, st.session_state.thread_id)
        st.markdown(r["answer"])
        show_sources(r["sources"])
        with st.expander("Raisonnement de l'agent (appels d'outils)"):
            st.json(r["trace"])
    st.session_state.messages.append({"role": "assistant", "content": r["answer"],
                                      "sources": r["sources"], "trace": r["trace"]})
