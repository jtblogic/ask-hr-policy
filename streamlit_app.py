import os
import streamlit as st
from rag_engine import LightweightHRPolicyRAG

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

os.makedirs("uploaded_policies", exist_ok=True)

st.set_page_config(page_title="HR Policy & Onboarding Assistant", page_icon="📋", layout="wide")

@st.cache_resource
def get_rag_engine():
    engine = LightweightHRPolicyRAG()
    # Auto-index sample handbook if bundled and index is empty
    default_pdf = "Company_HR_Policy_Handbook_2026.pdf"
    if not engine.list_documents() and os.path.exists(default_pdf):
        engine.ingest_pdf(default_pdf, default_pdf)
    return engine

rag = get_rag_engine()

# --- Sidebar ---
with st.sidebar:
    st.title("📋 HR Knowledge Base")
    st.caption("Lightweight Cloud Engine (<100 MB RAM)")

    uploaded_file = st.file_uploader("Upload HR Policy PDF", type=["pdf"])
    if uploaded_file is not None:
        if st.button("Index Policy PDF", use_container_width=True, type="primary"):
            with st.spinner("Indexing pages..."):
                save_path = os.path.join("uploaded_policies", uploaded_file.name)
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                stats = rag.ingest_pdf(save_path, uploaded_file.name)
                st.success(f"Indexed {stats['pages_processed']} pages ({stats['chunks_indexed']} chunks)!")

    st.divider()
    st.subheader("Indexed Policies")
    docs = rag.list_documents()
    if not docs:
        st.info("No PDFs indexed yet.")
    else:
        for d in docs:
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"✅ **{d['filename']}** ({d['indexed_pages']}p)")
            if col2.button("🗑️", key=f"del_{d['filename']}", help="Remove PDF"):
                rag.delete_document(d["filename"])
                st.rerun()

    st.divider()
    with st.expander("⚙️ Optional: Gemini AI Key"):
        default_secret_key = ""
        try:
            default_secret_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            default_secret_key = os.getenv("GEMINI_API_KEY", "")
        user_api_key = st.text_input(
            "Gemini API Key (Leave blank for 100% Free Local Mode)",
            value=default_secret_key,
            type="password",
        )

# --- Main Chat Area ---
st.title("Internal HR Policy & Onboarding Assistant")
st.caption("Exact Page Citations • Hybrid English + Hinglish Search • Anti-Hallucination Guardrails")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Namaste! Sample HR Policy Handbook pehle se indexed hai (ya aap sidebar se apni PDF upload kar sakte hain). English ya Hinglish mein sawal poochein — jaise: *notice period*, *saal mein kitni chutti milegi?*, ya *ghar se kaam*.",
            "citations": [],
            "guardrail": False,
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("guardrail"):
            st.warning(msg["content"])
        else:
            st.markdown(msg["content"])

        if msg.get("citations"):
            with st.expander("📌 Verified Source Citations & Page Numbers", expanded=True):
                for c in msg["citations"]:
                    st.markdown(
                        f"**Source:** `{c['source']}` | **Page {c['page']}** *(Match: {int(c['similarity'] * 100)}%)*\n"
                        f"> \"{c['excerpt']}\""
                    )

if prompt := st.chat_input("Ask HR (e.g., notice period / saal mein kitni chutti milegi?)"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching HR policies..."):
            res = rag.query(prompt, api_key=user_api_key)
            if res["guardrail_triggered"]:
                st.warning(res["answer"])
            else:
                st.markdown(res["answer"])

            if res["citations"]:
                with st.expander("📌 Verified Source Citations & Page Numbers", expanded=True):
                    for c in res["citations"]:
                        st.markdown(
                            f"**Source:** `{c['source']}` | **Page {c['page']}** *(Match: {int(c['similarity'] * 100)}%)*\n"
                            f"> \"{c['excerpt']}\""
                        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": res["answer"],
        "citations": res["citations"],
        "guardrail": res["guardrail_triggered"],
    })
