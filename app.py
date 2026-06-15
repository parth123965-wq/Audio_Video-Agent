import streamlit as st
from dotenv import load_dotenv
from utils.audio_process import process_input
from core.transcribe import transcribe_all
from core.summaries import get_summary
from core.extracter import get_title, get_key_decision, get_action_item, get_question
from core.rag_engine import create_rag_chain, ask_question

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Meeting Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
    background-color: #0a0a0f;
    color: #e8e4dc;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem 4rem; max-width: 1200px; }

/* Hero title */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #f5e642 0%, #ff6b35 60%, #e8e4dc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.25rem;
}
.hero-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    font-weight: 300;
    color: #666;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 2.5rem;
}

/* Divider */
.divider {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, #f5e642, transparent);
    margin: 2rem 0;
}

/* Card containers */
.result-card {
    background: #111118;
    border: 1px solid #1e1e2e;
    border-left: 3px solid #f5e642;
    border-radius: 4px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1.2rem;
    transition: border-color 0.2s;
}
.result-card:hover { border-left-color: #ff6b35; }
.card-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #f5e642;
    margin-bottom: 0.6rem;
}
.card-content {
    font-family: 'DM Mono', monospace;
    font-size: 0.85rem;
    line-height: 1.75;
    color: #c8c4bc;
    white-space: pre-wrap;
}

/* Title card special */
.title-card {
    background: linear-gradient(135deg, #141420 0%, #0a0a0f 100%);
    border: 1px solid #2a2a3e;
    border-left: 4px solid #ff6b35;
    border-radius: 4px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 2rem;
}
.title-text {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: #e8e4dc;
    margin: 0;
}

/* Inputs */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: #111118 !important;
    border: 1px solid #1e1e2e !important;
    border-radius: 4px !important;
    color: #e8e4dc !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.85rem !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #f5e642 !important;
    box-shadow: 0 0 0 1px #f5e64220 !important;
}

/* Select box */
.stSelectbox > div > div {
    background: #111118 !important;
    border: 1px solid #1e1e2e !important;
    color: #e8e4dc !important;
    font-family: 'DM Mono', monospace !important;
}

/* Buttons */
.stButton > button {
    background: #f5e642 !important;
    color: #0a0a0f !important;
    border: none !important;
    border-radius: 3px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    padding: 0.6rem 1.8rem !important;
    transition: all 0.15s !important;
}
.stButton > button:hover {
    background: #ff6b35 !important;
    transform: translateY(-1px);
}

/* File uploader */
.stFileUploader > div {
    background: #111118 !important;
    border: 1px dashed #2a2a3e !important;
    border-radius: 4px !important;
}

/* Chat messages */
.chat-bubble-user {
    background: #1a1a2e;
    border: 1px solid #2a2a3e;
    border-radius: 4px 4px 0 4px;
    padding: 0.8rem 1.2rem;
    margin: 0.5rem 0 0.5rem 3rem;
    font-size: 0.85rem;
    color: #e8e4dc;
}
.chat-bubble-ai {
    background: #111118;
    border: 1px solid #1e1e2e;
    border-left: 3px solid #f5e642;
    border-radius: 4px 4px 4px 0;
    padding: 0.8rem 1.2rem;
    margin: 0.5rem 3rem 0.5rem 0;
    font-size: 0.85rem;
    color: #c8c4bc;
    line-height: 1.7;
}
.chat-role {
    font-family: 'Syne', sans-serif;
    font-size: 0.6rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.chat-role.user { color: #888; }
.chat-role.ai { color: #f5e642; }

/* Section headers */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #444;
    margin: 2rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 0.8rem;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #1e1e2e;
}

/* Tag chips */
.tag-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.5rem; }
.tag-chip {
    background: #1a1a2e;
    border: 1px solid #2a2a3e;
    border-radius: 2px;
    padding: 0.25rem 0.7rem;
    font-size: 0.75rem;
    color: #8888bb;
    font-family: 'DM Mono', monospace;
}

/* Processing indicator */
.processing-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: #1a1a14;
    border: 1px solid #f5e64240;
    border-radius: 3px;
    padding: 0.4rem 0.9rem;
    font-size: 0.75rem;
    color: #f5e642;
    letter-spacing: 0.1em;
}

/* Radio buttons */
.stRadio > div { gap: 1rem; }
.stRadio label { font-size: 0.85rem !important; color: #c8c4bc !important; }

/* Spinner color */
.stSpinner > div { border-top-color: #f5e642 !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #0a0a0f; }
::-webkit-scrollbar-thumb { background: #2a2a3e; border-radius: 2px; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
for key in ["pipeline_result", "chat_history", "processing"]:
    if key not in st.session_state:
        st.session_state[key] = None if key != "chat_history" else []


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">AI Meeting Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Transcribe · Summarise · Extract · Chat</div>', unsafe_allow_html=True)
st.markdown('<hr class="divider">', unsafe_allow_html=True)


# ── Input Panel ───────────────────────────────────────────────────────────────
col_left, col_right = st.columns([3, 1], gap="large")

with col_left:
    st.markdown('<div class="section-header">Source</div>', unsafe_allow_html=True)
    source_type = st.radio(
        "Input type",
        ["YouTube URL", "Local File"],
        horizontal=True,
        label_visibility="collapsed",
    )

    source = None
    if source_type == "YouTube URL":
        source = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            label_visibility="collapsed",
        )
    else:
        uploaded = st.file_uploader(
            "Upload audio/video",
            type=["mp4", "mp3", "wav", "m4a", "webm", "mkv"],
            label_visibility="collapsed",
        )
        if uploaded:
            import tempfile, os
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1])
            tmp.write(uploaded.read())
            tmp.close()
            source = tmp.name

with col_right:
    st.markdown('<div class="section-header">Language</div>', unsafe_allow_html=True)
    language = st.selectbox(
        "Language",
        ["english", "hinglish"],
        label_visibility="collapsed",
    )

st.markdown("")
run_btn = st.button("⚡  Analyse", use_container_width=False)


# ── Pipeline execution ────────────────────────────────────────────────────────
if run_btn:
    if not source:
        st.warning("Please provide a YouTube URL or upload a file.")
    else:
        st.session_state.chat_history = []
        with st.spinner("Processing — this may take a moment…"):
            chunk = process_input(source)
            transcript = transcribe_all(chunk, language)
            title = get_title(transcription=transcript)
            summary = get_summary(tranascript=transcript)
            action_item = get_action_item(transcription=transcript)
            key_decision = get_key_decision(transcription=transcript)
            question = get_question(transcription=transcript)
            rag_chain = create_rag_chain(transcript=transcript)

        st.session_state.pipeline_result = {
            "title": title,
            "summary": summary,
            "action_item": action_item,
            "key_decision": key_decision,
            "question": question,
            "rag_chain": rag_chain,
        }


# ── Results ───────────────────────────────────────────────────────────────────
if st.session_state.pipeline_result:
    r = st.session_state.pipeline_result
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # Title
    st.markdown(
        f'<div class="title-card"><div class="title-text">📋 {r["title"]}</div></div>',
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown('<div class="section-header">Summary</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="result-card"><div class="card-content">{r["summary"]}</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-header">Key Decisions</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="result-card"><div class="card-content">{r["key_decision"]}</div></div>',
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown('<div class="section-header">Action Items</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="result-card"><div class="card-content">{r["action_item"]}</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-header">Questions Raised</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="result-card"><div class="card-content">{r["question"]}</div></div>',
            unsafe_allow_html=True,
        )

    # ── Chat ──────────────────────────────────────────────────────────────────
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Chat with your meeting</div>', unsafe_allow_html=True)

    # Render history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-bubble-user"><div class="chat-role user">You</div>{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="chat-bubble-ai"><div class="chat-role ai">AI</div>{msg["content"]}</div>',
                unsafe_allow_html=True,
            )

    # Input
    with st.form("chat_form", clear_on_submit=True):
        chat_cols = st.columns([5, 1], gap="small")
        with chat_cols[0]:
            user_input = st.text_input(
                "Ask a question",
                placeholder="Ask anything about the meeting…",
                label_visibility="collapsed",
            )
        with chat_cols[1]:
            send = st.form_submit_button("Send →", use_container_width=True)

    if send and user_input.strip():
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("Thinking…"):
            answer = ask_question(rag_chain=r["rag_chain"], question=user_input)
        st.session_state.chat_history.append({"role": "ai", "content": answer})
        st.rerun()