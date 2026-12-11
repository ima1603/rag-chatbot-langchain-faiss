import ast
import streamlit as st
from models.llm import get_gemini_flash_model
from utils.rag_utils import (
    load_scheme_data,
    create_vectorstore_from_documents,
    retrieve_relevant_chunks_with_scores,
)
from utils.websearch import get_web_search_tool
from config.config import GEMINI_API_KEY

RAG_DISTANCE_THRESHOLD = 1.65
RAG_NOT_FOUND_TOKEN = "NOT_FOUND_IN_RAG"

CUSTOM_CSS = """
<style>
/* Give top clearance below Streamlit header bar and allow sticky selection bar */
.block-container {
    padding-top: 3.5rem;
    padding-bottom: 2rem;
    max-width: 1100px;
}
section[data-testid="stMain"] div[data-testid="stMainBlockContainer"],
section[data-testid="stMain"] div[data-testid="stVerticalBlock"] {
    overflow: visible !important;
}

/* Sticky light rectangular selection area box with bold black text */
.st-key-selection_box {
    position: -webkit-sticky !important;
    position: sticky !important;
    top: 3.55rem !important;
    z-index: 990 !important;
    background-color: #e5e7eb !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 12px !important;
    padding: 0.75rem 1.15rem !important;
    margin-bottom: 1rem !important;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28) !important;
}
.st-key-selection_box p,
.st-key-selection_box span,
.st-key-selection_box label,
.selection-title {
    color: #000000 !important;
    font-weight: 700 !important;
}
.selection-title {
    font-size: 0.9rem;
    margin-bottom: 0.35rem;
    display: block;
}

/* Response Source Badges */
.source-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.22rem 0.68rem;
    border-radius: 999px;
    margin-top: 0.55rem;
}
.source-rag {
    background: rgba(16, 185, 129, 0.15);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.35);
}
.source-external {
    background: rgba(59, 130, 246, 0.16);
    color: #60a5fa;
    border: 1px solid rgba(59, 130, 246, 0.38);
}
.source-fallback-raw {
    background: rgba(245, 158, 11, 0.16);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.35);
}

/* Sidebar Light Grey Theme with Bold Black Text & Dark Boxes */
section[data-testid="stSidebar"] {
    background-color: #e5e7eb !important;
    border-right: 1px solid #cbd5e1;
}
section[data-testid="stSidebar"] > div {
    background-color: #e5e7eb !important;
}
section[data-testid="stSidebar"] div[data-testid="stSidebarHeader"] {
    height: 2.2rem !important;
    min-height: 2.2rem !important;
    padding: 0.35rem 0.75rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
    padding-top: 0.25rem !important;
    padding-bottom: 1rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
    gap: 0.5rem !important;
}
.sidebar-divider {
    border: none;
    border-top: 1px solid rgba(15, 23, 42, 0.2);
    margin: 0.45rem 0 0.35rem 0;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label,
section[data-testid="stSidebar"] div[data-testid="stRadio"] p,
section[data-testid="stSidebar"] div[data-testid="stRadio"] span,
section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] p {
    color: #000000 !important;
    font-weight: 700 !important;
}

.sidebar-brand {
    padding: 0.75rem 0.9rem;
    border-radius: 12px;
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #334155;
    margin-bottom: 0.45rem;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.15);
}
.sidebar-brand h3 {
    margin: 0;
    font-size: 1.1rem;
    font-weight: 700;
    color: #ffffff !important;
}
.sidebar-brand p {
    margin: 0.2rem 0 0 0;
    font-size: 0.78rem;
    font-weight: 700;
    color: #e2e8f0 !important;
    opacity: 1;
}
.sidebar-section-title {
    font-size: 0.86rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #000000 !important;
    opacity: 1;
    margin: 0.25rem 0 0.15rem 0;
}
.history-stats {
    display: flex;
    gap: 0.5rem;
    margin: 0.15rem 0 0.35rem 0;
}
.stat-chip {
    flex: 1;
    text-align: center;
    padding: 0.4rem 0.45rem;
    border-radius: 8px;
    font-size: 0.76rem;
    font-weight: 700;
    color: #ffffff !important;
    background-color: #1e293b;
    border: 1px solid #334155;
}

/* Dark sidebar buttons with bold white text */
section[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start;
    text-align: left;
    border-radius: 10px;
    padding: 0.52rem 0.8rem;
    font-size: 0.84rem;
    font-weight: 700 !important;
    color: #ffffff !important;
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    transition: background-color 0.15s ease, transform 0.1s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #0f172a !important;
    border-color: #475569 !important;
    color: #ffffff !important;
}
section[data-testid="stSidebar"] .stButton > button p,
section[data-testid="stSidebar"] .stButton > button span,
section[data-testid="stSidebar"] .stButton > button div {
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* Bright vibrant send button in chat input */
button[data-testid="stChatInputSubmitButton"] {
    background: linear-gradient(135deg, #06b6d4 0%, #10b981 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 50% !important;
    box-shadow: 0 2px 10px rgba(6, 182, 212, 0.45) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease, filter 0.15s ease !important;
}
button[data-testid="stChatInputSubmitButton"]:disabled {
    background: linear-gradient(135deg, #06b6d4 0%, #10b981 100%) !important;
    opacity: 0.85 !important;
    color: #ffffff !important;
}
button[data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {
    filter: brightness(1.12);
    transform: scale(1.06);
    box-shadow: 0 4px 14px rgba(16, 185, 129, 0.6) !important;
}
button[data-testid="stChatInputSubmitButton"] svg {
    fill: #ffffff !important;
    color: #ffffff !important;
}
</style>
"""


# --- HELPER FUNCTIONS ---

def _init_session_state():
    defaults = {
        "messages": [],
        "rag_history": [],
        "external_history": [],
        "all_history": [],
        "pending_prompt": None,
        "selected_history_item": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_chat_state():
    st.session_state.messages = []
    st.session_state.rag_history = []
    st.session_state.external_history = []
    st.session_state.all_history = []
    st.session_state.pending_prompt = None
    st.session_state.selected_history_item = None


def _record_history(prompt: str, response: str, source: str):
    if source == "not_found":
        return
    entry = {"prompt": prompt, "response": response, "source": source}
    st.session_state.all_history.append(entry)
    if source == "external":
        st.session_state.external_history.append(entry)
    else:
        st.session_state.rag_history.append(entry)


def _render_source_badge(source: str | None):
    if source == "rag":
        st.markdown(
            '<span class="source-badge source-rag">📚 Sourced from Local RAG Knowledge Base</span>',
            unsafe_allow_html=True,
        )
    elif source == "external":
        st.markdown(
            '<span class="source-badge source-external">🌐 External Sourced · Google Web Search</span>',
            unsafe_allow_html=True,
        )
    elif source == "not_found":
        st.markdown(
            '<span class="source-badge source-fallback-raw">📚 Not Found in RAG Database</span>',
            unsafe_allow_html=True,
        )


def get_chat_response(chat_model, messages, prompt_text):
    history_lines = []
    for msg in messages[:-1][-4:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        content = msg["content"]
        if role == "Assistant" and len(content) > 350:
            content = content[:350] + "..."
        history_lines.append(f"{role}: {content}")
    history_block = "\n".join(history_lines)

    if history_block:
        full_prompt = (
            f"Previous Conversation (for reference only when resolving pronouns like 'it' or 'this scheme'; "
            f"do NOT let earlier turn counts/limits override the current User Query or RESPONSE STYLE):\n"
            f"{history_block}\n\n{prompt_text}"
        )
    else:
        full_prompt = prompt_text

    return chat_model(full_prompt)


def format_web_result(search_result):
    if isinstance(search_result, dict) and "RelatedQnA" in search_result:
        formatted = ""
        for item in search_result["RelatedQnA"]:
            data = item.get("Data", {})
            question = data.get("question")
            answers = data.get("qnAAnswers", [])
            if question and answers:
                answer_text = answers[0].get("answer", "")
                link_data = answers[0].get("sourceLinks", [{}])[0]
                link = link_data.get("hyperLink", "")
                link_text = link_data.get("hyperLinkText", "Source")
                formatted += f"**{question}**\n{answer_text}\n🔗 [{link_text}]({link})\n\n"
        return f"🌐 Here's what I found via Google Search:\n\n{formatted}"

    parsed = search_result
    if isinstance(search_result, str) and search_result.strip().startswith("["):
        try:
            parsed = ast.literal_eval(search_result)
        except (ValueError, SyntaxError):
            parsed = search_result

    if isinstance(parsed, list):
        bullets = "\n".join([f"- {str(item)}" for item in parsed if str(item).strip()])
        return f"🌐 Here's what I found via Google Search:\n\n{bullets}"

    return f"🌐 Here's what I found via Google Search:\n\n{str(search_result)}"


def _is_rag_miss(response_text: str) -> bool:
    lower = response_text.strip().lower()
    return (
        RAG_NOT_FOUND_TOKEN.lower() in lower
        or "i don't know" in lower
        or "not sure" in lower
        or "not mentioned in the provided" in lower
        or "not available in the provided" in lower
        or len(lower) < 20
    )


def _mode_instructions(response_mode: str, is_web: bool = False) -> str:
    if response_mode == "Concise":
        if is_web:
            return (
                "RESPONSE STYLE — CONCISE:\n"
                "- Answer in 2-4 short sentences or at most 3 brief bullet points (under ~80 words total).\n"
                "- Give only the direct answer and key takeaway; omit extra background."
            )
        return (
            "RESPONSE STYLE — CONCISE:\n"
            "- Keep the entire response very short and scannable (under ~90 words total).\n"
            "- Show at most the top 3 matching schemes, using 1 short line per scheme (Scheme Name + main benefit/key rule only).\n"
            "- Omit start dates, full application steps, and lengthy eligibility sub-bullets unless specifically asked."
        )

    if is_web:
        return (
            "RESPONSE STYLE — DETAILED:\n"
            "- Provide a thorough, well-structured explanation covering all relevant facts, context, and links from the search results."
        )
    return (
        "RESPONSE STYLE — DETAILED:\n"
        "- Provide a comprehensive, well-structured breakdown of every matching scheme present in the Official Scheme Data.\n"
        "- For each scheme, clearly include all available fields: **Scheme Name**, **Benefits**, **Full Eligibility Criteria**, "
        "**Category**, **Start Date**, **Application Details (how to apply)**, **Region**, and **Official Source Link**."
    )


def _run_web_fallback(web_tool, chat_model, prompt, response_mode):
    search_result = web_tool.run(prompt)
    formatted_raw = format_web_result(search_result)
    mode_rules = _mode_instructions(response_mode, is_web=True)
    try:
        web_prompt = (
            f"You are a helpful assistant.\n"
            f"{mode_rules}\n\n"
            f"Use the Google Search results below to answer the user's question clearly.\n\n"
            f"Google Search Results:\n{search_result}\n\n"
            f"User Query: {prompt}"
        )
        return chat_model(web_prompt)
    except Exception:
        return formatted_raw


# --- CACHED RESOURCE LOADING ---

@st.cache_resource(show_spinner="Initializing Knowledge Base...")
def initialize_resources():
    """Load the LLM, scheme documents, FAISS vector store, and SerpAPI tool once."""
    model = get_gemini_flash_model()
    docs = load_scheme_data()
    vectorstore = create_vectorstore_from_documents(docs)
    web_tool = get_web_search_tool()
    return model, vectorstore, web_tool


# --- SIDEBAR ---

def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h3>🏛️ Civic Help Bot</h3>
                <p>Karnataka Scheme Intelligence</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-title">🧹 Clear Chat</div>', unsafe_allow_html=True)
        if st.button("🗑️ Clear Chat & History", use_container_width=True, key="clear_chat_button"):
            _clear_chat_state()
            st.rerun()

        st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-section-title">🕘 Chat History</div>', unsafe_allow_html=True)

        rag_count = len(st.session_state.rag_history)
        ext_count = len(st.session_state.external_history)
        st.markdown(
            f"""
            <div class="history-stats">
                <div class="stat-chip">📚 RAG: {rag_count}</div>
                <div class="stat-chip">🌐 External: {ext_count}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        history_view = st.radio(
            "Filter history by source",
            options=["RAG", "External Browser", "All"],
            index=0,
            horizontal=True,
            label_visibility="collapsed",
            key="history_filter_view",
        )

        if history_view == "RAG":
            items = st.session_state.rag_history
            empty_msg = "No RAG-sourced queries yet."
        elif history_view == "External Browser":
            items = st.session_state.external_history
            empty_msg = "No external browser queries yet."
        else:
            items = st.session_state.all_history
            empty_msg = "No chat history yet."

        if not items:
            st.caption(empty_msg)
        else:
            for idx, item in enumerate(reversed(items)):
                orig_idx = len(items) - 1 - idx
                prompt_text = item["prompt"]
                short_label = f"{prompt_text[:34]}..." if len(prompt_text) > 34 else prompt_text
                item_source = item.get("source", "rag")

                if item_source == "external":
                    btn_label = f"🌐 {short_label} · External Sourced"
                else:
                    btn_label = f"📚 {short_label}"

                if st.button(
                    btn_label,
                    key=f"history_{history_view}_{orig_idx}",
                    use_container_width=True,
                    help=prompt_text,
                ):
                    st.session_state.selected_history_item = item
                    st.rerun()


# --- MAIN CHAT PAGE ---

def _process_query(prompt, chat_model, vectorstore, web_tool, response_mode, use_web_fallback):
    mode_rules = _mode_instructions(response_mode, is_web=False)
    top_k = 3 if response_mode == "Concise" else 6

    chunks, best_score = retrieve_relevant_chunks_with_scores(vectorstore, prompt, k=top_k)
    context = "\n\n---\n\n".join([doc.page_content for doc in chunks])
    can_use_web = use_web_fallback and web_tool is not None
    rag_has_candidates = bool(chunks) and best_score <= RAG_DISTANCE_THRESHOLD

    if rag_has_candidates:
        rag_prompt = (
            f"You are a helpful assistant focused on Karnataka government schemes.\n"
            f"{mode_rules}\n\n"
            f"You have access to the following Official Scheme Data from our local RAG database.\n"
            f"1. Answer the user's question using ONLY the Official Scheme Data below.\n"
            f"2. Do NOT add any 'Source:' footer line at the end of your answer.\n"
            f"3. If the Official Scheme Data does NOT contain the answer to the user's question, "
            f"reply with ONLY the exact text `{RAG_NOT_FOUND_TOKEN}` and nothing else.\n\n"
            f"Official Scheme Data:\n{context}\n\n"
            f"User Query: {prompt}"
        )
        try:
            rag_answer = get_chat_response(chat_model, st.session_state.messages, rag_prompt)
            if _is_rag_miss(rag_answer):
                if can_use_web:
                    return _run_web_fallback(web_tool, chat_model, prompt, response_mode), "external"
                return "Sorry, I do not have data about that in the RAG database.", "not_found"
            return rag_answer, "rag"
        except Exception:
            if can_use_web:
                return _run_web_fallback(web_tool, chat_model, prompt, response_mode), "external"
            return "Sorry, I do not have data about that in the RAG database.", "not_found"
    else:
        if can_use_web:
            return _run_web_fallback(web_tool, chat_model, prompt, response_mode), "external"
        return "Sorry, I do not have data about that in the RAG database.", "not_found"


def chat_page():
    if not GEMINI_API_KEY:
        st.title("🤖 CIVIC HELP BOT")
        st.error(
            "GEMINI_API_KEY is not configured. Add it to your `.env` file locally "
            "or to **App settings -> Secrets** on Streamlit Community Cloud."
        )
        st.stop()

    chat_model, vectorstore, web_tool = initialize_resources()

    with st.container(border=True, key="selection_box"):
        ctrl_col1, ctrl_col2 = st.columns([1.2, 1.8])
        with ctrl_col1:
            st.markdown('<span class="selection-title">📝 Response Mode</span>', unsafe_allow_html=True)
            response_mode = st.radio(
                "Response Mode",
                options=["Concise", "Detailed"],
                index=0,
                horizontal=True,
                label_visibility="collapsed",
                key="response_mode_ctrl",
            )
        with ctrl_col2:
            st.markdown('<span class="selection-title">🌐 Web Search Fallback</span>', unsafe_allow_html=True)
            use_web_fallback = st.toggle(
                "Use Google Search fallback when not found in RAG",
                value=web_tool is not None,
                disabled=web_tool is None,
                help=None if web_tool is not None else "Set SERPAPI_KEY in .env or Streamlit Secrets to enable web fallback.",
            )

    user_input = st.chat_input("Ask about a scheme, eligibility, or benefit...")
    prompt = user_input or st.session_state.pop("pending_prompt", None)

    if prompt:
        st.session_state.selected_history_item = None

    selected_item = st.session_state.get("selected_history_item")

    if selected_item is not None and not prompt:
        bar_col1, bar_col2 = st.columns([3, 1])
        with bar_col1:
            st.caption("🕘 Showing saved conversation from history (not regenerated)")
        with bar_col2:
            if st.button("← Back to Full Chat", key="back_to_full_chat", use_container_width=True):
                st.session_state.selected_history_item = None
                st.rerun()

        with st.chat_message("user"):
            st.markdown(selected_item["prompt"])
        with st.chat_message("assistant"):
            st.markdown(selected_item["response"])
            _render_source_badge(selected_item.get("source"))
    else:
        # Starter prompt chips when chat is empty
        if not st.session_state.messages and not prompt:
            st.markdown("#### ✨ Quick Suggestions")
            starter_prompts = [
                "Schemes for general category",
                "Tell me about Gruha Lakshmi scheme",
                "Education loan and overseas scholarship schemes",
                "Marriage assistance schemes in Karnataka",
            ]
            s_cols = st.columns(2)
            for i, sp in enumerate(starter_prompts):
                with s_cols[i % 2]:
                    if st.button(f"💬 {sp}", key=f"starter_{i}", use_container_width=True):
                        st.session_state.pending_prompt = sp
                        st.rerun()

        # Render conversation messages with clean source badges
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    _render_source_badge(message.get("source"))

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching RAG knowledge base..."):
                response, source = _process_query(
                    prompt, chat_model, vectorstore, web_tool, response_mode, use_web_fallback
                )
            st.markdown(response)
            _render_source_badge(source)

        st.session_state.messages.append(
            {"role": "assistant", "content": response, "source": source}
        )
        _record_history(prompt, response, source)
        st.rerun()


def main():
    st.set_page_config(page_title="Karnataka Scheme ChatBot", page_icon="🤖", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()
    render_sidebar()
    chat_page()


if __name__ == "__main__":
    main()
