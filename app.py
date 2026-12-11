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

# --- HELPER FUNCTIONS ---

def get_chat_response(chat_model, messages, prompt_text):
    history_lines = []
    for msg in messages[:-1][-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_lines.append(f"{role}: {msg['content']}")
    history_block = "\n".join(history_lines)

    if history_block:
        full_prompt = f"Previous Conversation:\n{history_block}\n\n{prompt_text}"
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

def _run_web_fallback(web_tool, chat_model, prompt, response_mode):
    search_result = web_tool.run(prompt)
    formatted_raw = format_web_result(search_result)
    try:
        web_prompt = (
            f"You are a helpful assistant. Respond in a {response_mode.lower()} manner.\n"
            f"Use the Google Search results below to answer the user's question clearly.\n\n"
            f"Google Search Results:\n{search_result}\n\n"
            f"User Query: {prompt}"
        )
        synthesized = chat_model(web_prompt)
        return f"{synthesized}\n\n_Source: 🌐 Google Search (RAG fallback)_"
    except Exception:
        return f"{formatted_raw}\n\n_Source: 🌐 Google Search (RAG fallback)_"

# --- CACHED RESOURCE LOADING (THE FIX) ---
@st.cache_resource(show_spinner="Initializing Knowledge Base...")
def initialize_resources():
    """
    Loads the model, documents, and vector store ONLY ONCE.
    This prevents the app from re-embedding documents on every refresh,
    which was causing the '429 Too Many Requests' error.
    """
    model = get_gemini_flash_model()
    docs = load_scheme_data()
    # This expensive operation is now cached
    vectorstore = create_vectorstore_from_documents(docs)
    web_tool = get_web_search_tool()
    return model, vectorstore, web_tool

# --- MAIN PAGES ---

def chat_page():
    st.title("🤖 CIVIC HELP BOT ")
    st.markdown("_Helping you navigate Karnataka's government schemes and civic queries_")

    if not GEMINI_API_KEY:
        st.error(
            "GEMINI_API_KEY is not configured. Add it to your `.env` file locally "
            "or to **App settings -> Secrets** on Streamlit Community Cloud."
        )
        st.stop()

    # Load resources using the cached function
    chat_model, vectorstore, web_tool = initialize_resources()

    response_mode = st.radio("Response Mode", ["Concise", "Detailed"], horizontal=True)
    use_web_fallback = st.checkbox(
        "Use web search fallback if needed",
        value=web_tool is not None,
        disabled=web_tool is None,
        help=None if web_tool is not None else "Set SERPAPI_KEY in .env or Streamlit Secrets to enable web fallback.",
    )

    system_prompt = (
        f"You are a helpful assistant focused on Karnataka government schemes. "
        f"If the user asks something outside this domain, you may use external sources to help. "
        f"Respond in a {response_mode.lower()} manner."
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask about a scheme, eligibility, or benefit..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base..."):
                # 1st preference: always search the local RAG knowledge base first
                chunks, best_score = retrieve_relevant_chunks_with_scores(vectorstore, prompt, k=6)
                context = "\n\n---\n\n".join([doc.page_content for doc in chunks])
                can_use_web = use_web_fallback and web_tool is not None

                rag_has_candidates = bool(chunks) and best_score <= RAG_DISTANCE_THRESHOLD

                if rag_has_candidates:
                    rag_prompt = (
                        f"{system_prompt}\n\n"
                        f"You have access to the following Official Scheme Data from our local RAG database.\n"
                        f"1. Answer the user's question using ONLY the Official Scheme Data below.\n"
                        f"2. If multiple matching schemes are present, list the relevant ones clearly with benefits, eligibility, and source links.\n"
                        f"3. If the Official Scheme Data does NOT contain the answer to the user's question, "
                        f"reply with ONLY the exact text `{RAG_NOT_FOUND_TOKEN}` and nothing else.\n\n"
                        f"Official Scheme Data:\n{context}\n\n"
                        f"User Query: {prompt}"
                    )
                    try:
                        rag_answer = get_chat_response(chat_model, st.session_state.messages, rag_prompt)
                        if _is_rag_miss(rag_answer):
                            if can_use_web:
                                st.sidebar.markdown("🌐 Not found in RAG — falling back to Google Search")
                                response = _run_web_fallback(web_tool, chat_model, prompt, response_mode)
                            else:
                                response = "Sorry, I couldn't find an answer to that in the stored scheme data."
                        else:
                            st.sidebar.markdown("📚 Answered from RAG knowledge base")
                            response = f"{rag_answer}\n\n_Source: 📚 Local RAG Scheme Database_"
                    except Exception as llm_error:
                        # If LLM is temporarily unavailable, still return matched RAG records directly
                        st.sidebar.markdown("📚 LLM unavailable — showing matched RAG records")
                        response = (
                            f"⚠️ AI summary temporarily unavailable ({llm_error}), "
                            f"but here are the matching schemes from the local RAG database:\n\n{context}"
                        )
                else:
                    # 2nd preference: fall back to Google Search when RAG has no relevant match
                    if can_use_web:
                        st.sidebar.markdown("🌐 No match in RAG — falling back to Google Search")
                        response = _run_web_fallback(web_tool, chat_model, prompt, response_mode)
                    else:
                        response = "Sorry, I couldn’t find any relevant scheme data in the local database."

                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})

def instructions_page():
    st.title("📘 Instructions")
    st.markdown("Follow setup steps in the sidebar. Ensure API keys are set in `config/config.py`.")

def main():
    st.set_page_config(page_title="Karnataka Scheme ChatBot", page_icon="🤖", layout="wide")

    # ✅ Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.title("Chat Controls")
        if st.button("🗑️ Clear Chat", use_container_width=True, key="clear_chat_button"):
            st.session_state.messages = []
            st.rerun()

        st.markdown("### 🕘 Chat History")
        for i, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                if st.button(f"🔁 {msg['content'][:40]}", key=f"history_{i}"):
                    st.session_state.messages.append({"role": "user", "content": msg["content"]})
                    st.rerun()

    chat_page()

if __name__ == "__main__":
    main()