import os
import sys
from pathlib import Path
from typing import Optional, List, Dict

import requests
import streamlit as st

# Ensure project root is on sys.path for Streamlit Cloud & local runs
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import (
    get_setting,
    get_google_api_key,
    is_qdrant_cloud,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)
from backend.app.database import SessionLocal, init_db
from backend.app.ml.fault_diagnosis import diagnoser
from backend.app.rag.ingestion import (
    get_embedder,
    get_qdrant_client,
    get_bm25_index,
)
from backend.app.rag.router import handle_chat
from backend.services.auth_service import (
    register_user,
    authenticate_user,
    issue_token_for_user,
    get_user_from_token,
    get_or_create_guest_user,
)
from backend.services.chat_service import (
    get_user_sessions,
    get_session_messages,
    delete_session,
    process_chat_message,
)
from backend.services.document_service import (
    save_and_index_document,
    list_user_documents,
    delete_user_document,
    list_available_sample_docs,
    ingest_sample_docs,
)


st.set_page_config(
    page_title="SubBot | Substation Maintenance AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Initializing AI models and vector store...")
def bootstrap_local_backend():
    """Initialize SQLite schema, embedder, Qdrant connection, and BM25 sync once per server process."""
    init_db()
    embedder = get_embedder()
    qdrant_error = None
    try:
        get_qdrant_client()
        bm25_idx = get_bm25_index()
        bm25_idx.sync_from_qdrant()
    except Exception as exc:
        qdrant_error = str(exc)
    return {
        "embed_dim": embedder.get_sentence_embedding_dimension(),
        "qdrant_error": qdrant_error,
    }


def get_backend_mode() -> Optional[str]:
    """Return external FastAPI URL if configured; otherwise None for direct Python mode."""
    url = get_setting("BACKEND_API_URL")
    return url.rstrip("/") if url else None


# ---------------------------------------------------------------------------
# Unified Data Access Layer (Direct Python Backend OR External FastAPI URL)
# ---------------------------------------------------------------------------

def api_headers() -> Dict[str, str]:
    token = st.session_state.get("jwt_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def ensure_authenticated_user():
    """Restore user from JWT token or auto-initialize demo engineer session."""
    api_url = get_backend_mode()
    if api_url:
        if st.session_state.get("jwt_token") and st.session_state.get("username"):
            return
        try:
            res = requests.post(
                f"{api_url}/auth/login",
                data={"username": "demo_engineer", "password": "subbot-demo-user"},
                timeout=10,
            )
            if res.status_code != 200:
                requests.post(
                    f"{api_url}/auth/register",
                    json={"username": "demo_engineer", "password": "subbot-demo-user"},
                    timeout=10,
                )
                res = requests.post(
                    f"{api_url}/auth/login",
                    data={"username": "demo_engineer", "password": "subbot-demo-user"},
                    timeout=10,
                )
            if res.status_code == 200:
                st.session_state["jwt_token"] = res.json()["access_token"]
                st.session_state["username"] = "demo_engineer"
        except Exception as exc:
            st.error(f"Could not connect to external FastAPI backend ({api_url}): {exc}")
        return

    with SessionLocal() as db:
        token = st.session_state.get("jwt_token")
        if token:
            user = get_user_from_token(db, token)
            if user:
                st.session_state["user_id"] = user.id
                st.session_state["username"] = user.username
                return

        guest = get_or_create_guest_user(db)
        st.session_state["jwt_token"] = issue_token_for_user(guest)
        st.session_state["user_id"] = guest.id
        st.session_state["username"] = guest.username


def do_login(username: str, password: str) -> Optional[str]:
    api_url = get_backend_mode()
    if api_url:
        res = requests.post(
            f"{api_url}/auth/login",
            data={"username": username, "password": password},
            timeout=15,
        )
        if res.status_code != 200:
            return res.json().get("detail", "Login failed.")
        st.session_state["jwt_token"] = res.json()["access_token"]
        st.session_state["username"] = username
        st.session_state["active_session_id"] = None
        st.session_state["messages"] = []
        return None

    with SessionLocal() as db:
        user = authenticate_user(db, username, password)
        if not user:
            return "Incorrect username or password."
        st.session_state["jwt_token"] = issue_token_for_user(user)
        st.session_state["user_id"] = user.id
        st.session_state["username"] = user.username
        st.session_state["active_session_id"] = None
        st.session_state["messages"] = []
    return None


def do_register(username: str, password: str) -> Optional[str]:
    api_url = get_backend_mode()
    if api_url:
        res = requests.post(
            f"{api_url}/auth/register",
            json={"username": username, "password": password},
            timeout=15,
        )
        if res.status_code != 200:
            return res.json().get("detail", "Registration failed.")
        return do_login(username, password)

    with SessionLocal() as db:
        try:
            user = register_user(db, username, password)
        except ValueError as exc:
            return str(exc)
        st.session_state["jwt_token"] = issue_token_for_user(user)
        st.session_state["user_id"] = user.id
        st.session_state["username"] = user.username
        st.session_state["active_session_id"] = None
        st.session_state["messages"] = []
    return None


def fetch_chats() -> List[Dict]:
    api_url = get_backend_mode()
    if api_url:
        try:
            res = requests.get(f"{api_url}/chats", headers=api_headers(), timeout=15)
            return res.json() if res.status_code == 200 else []
        except Exception:
            return []

    user_id = st.session_state.get("user_id")
    if not user_id:
        return []
    with SessionLocal() as db:
        sessions = get_user_sessions(db, user_id)
        return [{"id": s.id, "title": s.title, "created_at": s.created_at} for s in sessions]


def fetch_session_messages(session_id: int) -> List[Dict]:
    api_url = get_backend_mode()
    if api_url:
        res = requests.get(f"{api_url}/chats/{session_id}", headers=api_headers(), timeout=15)
        if res.status_code == 200:
            return res.json().get("messages", [])
        return []

    user_id = st.session_state.get("user_id")
    with SessionLocal() as db:
        data = get_session_messages(db, user_id, session_id)
        return data["messages"] if data else []


def remove_chat_session(session_id: int) -> None:
    api_url = get_backend_mode()
    if api_url:
        requests.delete(f"{api_url}/chats/{session_id}", headers=api_headers(), timeout=15)
        return

    user_id = st.session_state.get("user_id")
    with SessionLocal() as db:
        delete_session(db, user_id, session_id)


def send_chat_turn(
    content: str,
    session_id: Optional[int],
    attached_file=None,
) -> Dict:
    api_url = get_backend_mode()
    if api_url:
        data = {"content": content}
        if session_id is not None:
            data["session_id"] = str(session_id)
        files = None
        if attached_file is not None:
            files = {"file": (attached_file.name, attached_file.getvalue())}
        res = requests.post(
            f"{api_url}/chat",
            headers=api_headers(),
            data=data,
            files=files,
            timeout=120,
        )
        if res.status_code != 200:
            raise RuntimeError(res.json().get("detail", "Backend chat request failed."))
        return res.json()

    user_id = st.session_state["user_id"]
    attached_filename = attached_file.name if attached_file is not None else None
    attached_bytes = attached_file.getvalue() if attached_file is not None else None
    with SessionLocal() as db:
        return process_chat_message(
            db=db,
            user_id=user_id,
            content=content,
            session_id=session_id,
            attached_filename=attached_filename,
            attached_bytes=attached_bytes,
        )


def fetch_documents() -> List[Dict]:
    api_url = get_backend_mode()
    if api_url:
        try:
            res = requests.get(f"{api_url}/documents", headers=api_headers(), timeout=15)
            return res.json() if res.status_code == 200 else []
        except Exception:
            return []

    user_id = st.session_state.get("user_id")
    if not user_id:
        return []
    with SessionLocal() as db:
        return list_user_documents(db, user_id)


def upload_kb_document(filename: str, file_bytes: bytes) -> Dict:
    api_url = get_backend_mode()
    if api_url:
        res = requests.post(
            f"{api_url}/documents",
            headers=api_headers(),
            files={"file": (filename, file_bytes)},
            timeout=180,
        )
        if res.status_code != 200:
            raise RuntimeError(res.json().get("detail", "Upload failed."))
        return res.json()

    user_id = st.session_state["user_id"]
    with SessionLocal() as db:
        return save_and_index_document(db, user_id, filename, file_bytes, prefix="kb")


def remove_kb_document(doc_id: int) -> None:
    api_url = get_backend_mode()
    if api_url:
        requests.delete(f"{api_url}/documents/{doc_id}", headers=api_headers(), timeout=15)
        return

    user_id = st.session_state["user_id"]
    with SessionLocal() as db:
        delete_user_document(db, user_id, doc_id)


# ---------------------------------------------------------------------------
# UI Rendering Helpers
# ---------------------------------------------------------------------------

def render_assistant_message(content: str, sources: Optional[List[Dict]] = None):
    lines = (content or "").split("\n")
    warning_lines = []
    body_lines = []
    for line in lines:
        low = line.lower()
        if any(w in low for w in ("warning", "danger", "caution", "lockout", "loto")) and line.strip():
            warning_lines.append(line.strip())
        else:
            body_lines.append(line)

    if warning_lines:
        st.warning("\n\n".join(warning_lines), icon="⚠️")

    body_text = "\n".join(body_lines).strip()
    if body_text:
        st.markdown(body_text)

    if sources:
        st.caption(
            "**Sources:** "
            + " | ".join(f"`{s.get('file', 'Unknown')} (Page {s.get('page', '1')})`" for s in sources)
        )


def main():
    backend_url = get_backend_mode()
    boot_info = {"embed_dim": 384, "qdrant_error": None}
    if not backend_url:
        boot_info = bootstrap_local_backend()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "active_session_id" not in st.session_state:
        st.session_state["active_session_id"] = None
    if "pending_prompt" not in st.session_state:
        st.session_state["pending_prompt"] = None

    ensure_authenticated_user()

    # -----------------------------------------------------------------------
    # Sidebar
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.title("⚡ SubBot")
        st.caption("AI-Powered Electrical Substation Maintenance Assistant")

        if st.button("➕ New Chat", use_container_width=True, type="primary"):
            st.session_state["active_session_id"] = None
            st.session_state["messages"] = []
            st.rerun()

        st.divider()

        # System & Deployment Status
        with st.expander("System Status", expanded=False):
            api_ok = bool(get_google_api_key())
            st.write(f"**Gemini API:** {'✅ Configured' if api_ok else '❌ Missing GOOGLE_API_KEY'}")
            if backend_url:
                st.write(f"**Backend Mode:** 🌐 FastAPI (`{backend_url}`)")
            else:
                q_mode = "☁️ Qdrant Cloud" if is_qdrant_cloud() else "💾 Local Qdrant"
                st.write(f"**Backend Mode:** 🐍 Direct Python")
                st.write(f"**Vector DB:** {q_mode} (`{COLLECTION_NAME}`)")
                st.write(f"**Embedder:** `{EMBEDDING_MODEL}` ({boot_info['embed_dim']}d)")
                if boot_info.get("qdrant_error"):
                    st.error(f"Qdrant error: {boot_info['qdrant_error']}")
            if not is_qdrant_cloud() and not backend_url:
                st.info(
                    "Running with local Qdrant storage. Set `QDRANT_URL` and `QDRANT_API_KEY` "
                    "in Streamlit Secrets for persistent cloud vector storage."
                )

        # Recent Chats
        st.subheader("Recent Chats")
        chats = fetch_chats()
        if not chats:
            st.caption("No saved chat sessions yet.")
        else:
            for chat in chats[:15]:
                c1, c2 = st.columns([5, 1])
                label = chat.get("title") or f"Chat #{chat['id']}"
                is_active = st.session_state.get("active_session_id") == chat["id"]
                with c1:
                    if st.button(
                        label,
                        key=f"chat_sel_{chat['id']}",
                        use_container_width=True,
                        type="secondary" if not is_active else "primary",
                    ):
                        st.session_state["active_session_id"] = chat["id"]
                        st.session_state["messages"] = fetch_session_messages(chat["id"])
                        st.rerun()
                with c2:
                    if st.button("🗑️", key=f"chat_del_{chat['id']}", help="Delete chat"):
                        remove_chat_session(chat["id"])
                        if is_active:
                            st.session_state["active_session_id"] = None
                            st.session_state["messages"] = []
                        st.rerun()

        st.divider()

        # JWT Auth Account Switcher
        st.subheader("Account")
        st.caption(f"Signed in as **{st.session_state.get('username', 'demo_engineer')}**")
        with st.expander("Login / Register", expanded=False):
            auth_mode = st.radio("Mode", ["Login", "Register"], horizontal=True, label_visibility="collapsed")
            u_in = st.text_input("Username", key="auth_u")
            p_in = st.text_input("Password", type="password", key="auth_p")
            if st.button(auth_mode, use_container_width=True):
                if not u_in.strip() or not p_in:
                    st.error("Enter both username and password.")
                else:
                    err = do_login(u_in, p_in) if auth_mode == "Login" else do_register(u_in, p_in)
                    if err:
                        st.error(err)
                    else:
                        st.success(f"Authenticated as {u_in}")
                        st.rerun()

    # -----------------------------------------------------------------------
    # Main Tabs: Assistant Chat | Knowledge Base | Fault Diagnosis
    # -----------------------------------------------------------------------
    tab_chat, tab_docs, tab_fault = st.tabs(
        ["💬 Maintenance Chat", "📚 Knowledge Base PDFs", "🔧 Fault Diagnosis"]
    )

    with tab_chat:
        if not get_google_api_key() and not backend_url:
            st.warning(
                "`GOOGLE_API_KEY` (or `GEMINI_API_KEY`) is not set. Add it in `.streamlit/secrets.toml` "
                "(or Streamlit Cloud Secrets) to enable Gemini answers and scanned PDF OCR."
            )

        # Quick suggestion chips when chat is empty
        if not st.session_state["messages"]:
            st.markdown("### What are you working on today?")
            st.caption(
                "Ask about substation equipment manuals, safety SOPs, maintenance checklists, "
                "or paste three-phase current/voltage readings for fault diagnosis."
            )
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button("⚡ Fault Diagnosis Sample", use_container_width=True):
                    st.session_state["pending_prompt"] = (
                        "Ia=-151.29, Ib=-9.68, Ic=85.80, Va=0.40, Vb=-0.13, Vc=-0.27"
                    )
                    st.rerun()
            with col2:
                if st.button("🦺 Circuit Breaker Safety SOP", use_container_width=True):
                    st.session_state["pending_prompt"] = (
                        "What are the standard safety SOPs for vacuum circuit breaker maintenance?"
                    )
                    st.rerun()
            with col3:
                if st.button("📋 Transformer Checklist", use_container_width=True):
                    st.session_state["pending_prompt"] = (
                        "Provide the routine inspection and maintenance checklist for distribution transformers."
                    )
                    st.rerun()

        # Render message history
        for msg in st.session_state["messages"]:
            role = msg.get("role", "assistant")
            with st.chat_message(role):
                if role == "assistant":
                    render_assistant_message(msg.get("content", ""), msg.get("sources"))
                else:
                    if msg.get("file"):
                        st.caption(f"📎 Attached: `{msg['file']}`")
                    st.markdown(msg.get("content", ""))

        # Optional per-message attachment uploader
        with st.expander("📎 Attach a PDF, image, or text file to your next message", expanded=False):
            chat_attachment = st.file_uploader(
                "Upload document for immediate analysis & indexing",
                type=["pdf", "png", "jpg", "jpeg", "txt"],
                key="chat_file_uploader",
            )

        prompt_text = st.chat_input("Ask SubBot about substation maintenance, SOPs, checklists, or fault readings...")
        if st.session_state.get("pending_prompt"):
            prompt_text = st.session_state.pop("pending_prompt")

        if prompt_text:
            display_user_msg = {
                "role": "user",
                "content": prompt_text,
                "file": chat_attachment.name if chat_attachment else None,
            }
            st.session_state["messages"].append(display_user_msg)

            with st.chat_message("user"):
                if chat_attachment:
                    st.caption(f"📎 Attached: `{chat_attachment.name}`")
                st.markdown(prompt_text)

            with st.chat_message("assistant"):
                spinner_msg = (
                    "Extracting, OCR-processing, and indexing document..."
                    if chat_attachment
                    else "Retrieving context (Qdrant + BM25 RRF) and generating answer..."
                )
                with st.spinner(spinner_msg):
                    try:
                        resp = send_chat_turn(
                            content=prompt_text,
                            session_id=st.session_state.get("active_session_id"),
                            attached_file=chat_attachment,
                        )
                        st.session_state["active_session_id"] = resp.get("session_id")
                        asst_msg = {
                            "role": "assistant",
                            "content": resp.get("content", ""),
                            "sources": resp.get("sources", []),
                        }
                        st.session_state["messages"].append(asst_msg)
                        render_assistant_message(asst_msg["content"], asst_msg["sources"])
                    except Exception as exc:
                        st.error(f"Failed to process chat request: {exc}")

    with tab_docs:
        st.subheader("Knowledge Base Document Manager")
        st.caption(
            "Uploaded PDFs (normal or scanned), images, and text files are processed, chunked, "
            "embedded with `BAAI/bge-small-en-v1.5`, and stored in Qdrant + BM25 for hybrid retrieval."
        )

        uploaded_files = st.file_uploader(
            "Upload Substation Manuals, Safety Bulletins, or SOPs",
            type=["pdf", "png", "jpg", "jpeg", "txt"],
            accept_multiple_files=True,
            key="kb_uploader",
        )
        if uploaded_files and st.button("Index Uploaded Files", type="primary"):
            for uf in uploaded_files:
                with st.spinner(f"Processing and indexing `{uf.name}`..."):
                    try:
                        upload_kb_document(uf.name, uf.getvalue())
                        st.success(f"Indexed `{uf.name}` successfully.")
                    except Exception as exc:
                        st.error(f"Failed to index `{uf.name}`: {exc}")
            st.rerun()

        # Sample documents bundled in data/sample_docs/
        if not backend_url:
            samples = list_available_sample_docs()
            if samples:
                with st.expander("📦 Load Bundled Substation Sample Manuals", expanded=False):
                    selected_samples = st.multiselect(
                        "Select sample manuals to index into Qdrant & BM25:",
                        options=samples,
                        default=samples[:3],
                    )
                    if st.button("Index Selected Samples") and selected_samples:
                        with st.spinner("Indexing sample manuals..."):
                            with SessionLocal() as db:
                                indexed = ingest_sample_docs(
                                    db, st.session_state["user_id"], selected_samples
                                )
                        st.success(f"Indexed {len(indexed)} sample document(s).")
                        st.rerun()

        st.divider()
        st.markdown("#### Indexed Documents")
        docs = fetch_documents()
        if not docs:
            st.info("No documents indexed yet. Upload a PDF above or load the bundled sample manuals.")
        else:
            for d in docs:
                col_a, col_b, col_c = st.columns([5, 2, 1])
                with col_a:
                    st.write(f"📄 **{d['filename']}**")
                with col_b:
                    chunk_info = f" ({d['chunks']} chunks)" if d.get("chunks") else ""
                    st.write("✅ Indexed" + chunk_info if d.get("indexed") else "⏳ Pending")
                with col_c:
                    if st.button("Delete", key=f"del_doc_{d['id']}"):
                        remove_kb_document(d["id"])
                        st.rerun()

    with tab_fault:
        st.subheader("Electrical Fault Detection & Classification")
        st.caption(
            "Uses the trained Random Forest fault detector and XGBoost multi-class fault classifier "
            "on three-phase currents (`Ia, Ib, Ic`) and per-unit voltages (`Va, Vb, Vc`)."
        )

        preset = st.selectbox(
            "Load Sample Sensor Reading",
            [
                "Custom Input",
                "Normal Operation (No Fault)",
                "Line A to Ground Fault (1001)",
            ],
        )
        defaults = {
            "Custom Input": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "Normal Operation (No Fault)": (-170.47, 9.22, 161.25, 0.054, -0.660, 0.605),
            "Line A to Ground Fault (1001)": (-151.29, -9.68, 85.80, 0.401, -0.133, -0.268),
        }[preset]

        c1, c2, c3 = st.columns(3)
        with c1:
            ia = st.number_input("Ia (Current Phase A)", value=float(defaults[0]), format="%.4f")
            va = st.number_input("Va (Voltage Phase A)", value=float(defaults[3]), format="%.4f")
        with c2:
            ib = st.number_input("Ib (Current Phase B)", value=float(defaults[1]), format="%.4f")
            vb = st.number_input("Vb (Voltage Phase B)", value=float(defaults[4]), format="%.4f")
        with c3:
            ic = st.number_input("Ic (Current Phase C)", value=float(defaults[2]), format="%.4f")
            vc = st.number_input("Vc (Voltage Phase C)", value=float(defaults[5]), format="%.4f")

        include_sop = st.checkbox("Also retrieve safety SOP & mitigation steps from Knowledge Base", value=True)

        if st.button("Run Fault Diagnosis", type="primary"):
            reading_str = f"Ia={ia}, Ib={ib}, Ic={ic}, Va={va}, Vb={vb}, Vc={vc}"
            with st.spinner("Running fault detection & classification..."):
                if include_sop:
                    if backend_url:
                        res = send_chat_turn(reading_str, st.session_state.get("active_session_id"))
                        render_assistant_message(res.get("content", ""), res.get("sources"))
                    else:
                        res = handle_chat(reading_str)
                        render_assistant_message(res.get("answer", ""), res.get("sources"))
                else:
                    diag = diagnoser.diagnose(reading_str)
                    st.info(diag or "Unable to parse sensor readings.")


if __name__ == "__main__":
    main()
