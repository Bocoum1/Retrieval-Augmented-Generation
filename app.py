import hashlib

import streamlit as st

from rag.bm25 import BM25Store
from rag.chunking import build_chunks
from rag.config import settings
from rag.generator import GenerationError
from rag.loaders import load_document
from rag.memory import append_history
from rag.pipeline import QueryOptions, answer_query
from rag.retriever import HybridRetriever
from rag.vector_store import VectorStore

st.set_page_config(page_title="Assistant RAG local", page_icon="📚", layout="wide")
st.title("Assistant RAG local")
st.caption("PDF / DOCX / TXT · recherche hybride · reranking · citations · Ollama")


def empty_rag_state():
    return {
        "vector_store": None,
        "bm25_store": None,
        "retriever": None,
        "files_signature": None,
        "chunks_count": 0,
    }


def uploaded_files_signature(files):
    signature = []
    for file in files:
        data = file.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        signature.append((file.name, file.type, len(data), digest))
    return tuple(signature)


def uploaded_file_size(file) -> int:
    return getattr(file, "size", len(file.getvalue()))


if "history" not in st.session_state:
    st.session_state.history = ""

if "messages" not in st.session_state:
    st.session_state.messages = []

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

if "rag_state" not in st.session_state:
    st.session_state.rag_state = empty_rag_state()

state = st.session_state.rag_state


with st.sidebar:
    st.header("Réglages")
    ollama_model = st.text_input("Modèle Ollama", value=settings.ollama_model)
    top_k_vector = st.slider("Top-k vectoriel", 2, 20, settings.top_k_vector)
    top_k_bm25 = st.slider("Top-k BM25", 2, 20, settings.top_k_bm25)
    top_k_fused = st.slider("Top-k fusion", 2, 20, settings.top_k_fused)
    top_k_rerank = st.slider("Top-k reranking", 1, 10, settings.top_k_rerank)
    st.caption(f"Taille maximale par fichier : {settings.max_upload_size_mb} Mo")

    if st.button("Réinitialiser"):
        for key in ["history", "messages", "indexed_files", "rag_state"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()


uploaded_files = st.file_uploader(
    "Ajoute un ou plusieurs documents, puis pose une question",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
)

if uploaded_files:
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    oversized_files = [file.name for file in uploaded_files if uploaded_file_size(file) > max_bytes]

    if oversized_files:
        state.update(empty_rag_state())
        st.session_state.indexed_files = []
        st.error(
            "Fichier(s) trop volumineux : "
            + ", ".join(oversized_files)
            + f". Limite : {settings.max_upload_size_mb} Mo par fichier."
        )
    else:
        current_signature = uploaded_files_signature(uploaded_files)

        if state["files_signature"] != current_signature:
            documents = []
            indexed_files = []
            for file in uploaded_files:
                try:
                    file.seek(0)
                    file_docs = load_document(file)
                    documents.extend(file_docs)
                    if file_docs:
                        indexed_files.append(file.name)
                    else:
                        st.warning(f"Aucun texte exploitable dans {file.name}.")
                except Exception as exc:
                    st.error(f"Erreur sur {file.name} : {exc}")

            chunks = build_chunks(documents)
            if chunks:
                try:
                    with st.spinner("Création des index vectoriel et lexical..."):
                        vector_store = VectorStore()
                        vector_store.build(chunks)
                        bm25_store = BM25Store(chunks)
                        retriever = HybridRetriever(vector_store, bm25_store)
                except Exception as exc:
                    state.update(empty_rag_state())
                    st.session_state.indexed_files = []
                    st.error(f"Impossible de construire l'index : {exc}")
                else:
                    state["vector_store"] = vector_store
                    state["bm25_store"] = bm25_store
                    state["retriever"] = retriever
                    state["files_signature"] = current_signature
                    state["chunks_count"] = len(chunks)
                    st.session_state.indexed_files = indexed_files
                    st.success(
                        f"{len(indexed_files)} document(s) indexé(s), "
                        f"{len(chunks)} passages générés."
                    )
            else:
                state.update(empty_rag_state())
                state["files_signature"] = current_signature
                st.session_state.indexed_files = []
                st.warning("Aucun texte exploitable n'a été trouvé dans les documents importés.")
        else:
            st.info(
                f"{len(st.session_state.indexed_files)} document(s) déjà indexé(s), "
                f"{state['chunks_count']} passages disponibles."
            )
else:
    if state["files_signature"] is not None:
        state.update(empty_rag_state())
        st.session_state.indexed_files = []

if st.session_state.indexed_files:
    with st.expander("Fichiers indexés"):
        for name in st.session_state.indexed_files:
            st.write(f"- {name}")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


query = st.chat_input("Pose une question sur les documents")

if query:
    with st.chat_message("user"):
        st.write(query)

    st.session_state.messages.append({"role": "user", "content": query})

    if state["retriever"] is None:
        answer = "Ajoute d'abord un ou plusieurs documents."
        with st.chat_message("assistant"):
            st.write(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
    else:
        try:
            options = QueryOptions(
                ollama_model=ollama_model,
                top_k_vector=top_k_vector,
                top_k_bm25=top_k_bm25,
                top_k_fused=top_k_fused,
                top_k_rerank=top_k_rerank,
            )
            with st.spinner("Recherche dans les documents et génération..."):
                result = answer_query(
                    query=query,
                    retriever=state["retriever"],
                    history=st.session_state.history,
                    options=options,
                )

            final_answer = result["answer"]
            if result["citations"]:
                final_answer += "\n\n**Sources citées**\n"
                final_answer += "\n".join(f"- {c}" for c in result["citations"])

            with st.chat_message("assistant"):
                st.write(final_answer)

                with st.expander("Diagnostic RAG"):
                    st.markdown("**Passages retenus après reranking**")
                    for i, item in enumerate(result["reranked"], start=1):
                        chunk = item["chunk"]
                        st.markdown(
                            f"**[{i}] {chunk.source}**"
                            + (f" — page {chunk.page}" if chunk.page else "")
                        )
                        st.caption(
                            f"fusion_score={item.get('fusion_score', 0):.4f} • "
                            f"rerank_score={item.get('rerank_score', 0):.4f}"
                        )
                        st.write(chunk.content)

            st.session_state.messages.append({"role": "assistant", "content": final_answer})
            st.session_state.history = append_history(
                st.session_state.history,
                query,
                result["answer"],
            )

        except GenerationError as exc:
            err = str(exc)
            with st.chat_message("assistant"):
                st.error(err)
            st.session_state.messages.append({"role": "assistant", "content": err})
        except Exception as exc:
            err = f"Une erreur inattendue est survenue : {exc}"
            with st.chat_message("assistant"):
                st.error(err)
            st.session_state.messages.append({"role": "assistant", "content": err})
