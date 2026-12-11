import os
from dotenv import load_dotenv

load_dotenv()


def get_config_value(key: str, default: str | None = None) -> str | None:
    """Read a config value from environment variables, falling back to Streamlit secrets."""
    value = os.getenv(key)
    if value is not None and value.strip() != "":
        return value.strip()

    try:
        import streamlit as st

        if key in st.secrets:
            secret_value = st.secrets[key]
            if secret_value is not None and str(secret_value).strip() != "":
                return str(secret_value).strip()
    except Exception:
        # Secrets file may not exist when running locally or outside Streamlit.
        pass

    return default


EMBEDDING_MODEL_NAME = get_config_value(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)

GEMINI_API_KEY = get_config_value("GEMINI_API_KEY")
GEMINI_MODEL_NAME = get_config_value("GEMINI_MODEL_NAME", "gemini-2.5-flash")

GROQ_API_KEY = get_config_value("GROQ_API_KEY")
GROQ_MODEL_NAME = get_config_value("GROQ_MODEL_NAME", "mixtral-8x7b")

SERPAPI_KEY = get_config_value("SERPAPI_KEY", "")
