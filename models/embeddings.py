from langchain_community.embeddings import HuggingFaceEmbeddings
from config.config import EMBEDDING_MODEL_NAME


def get_embedding_model():
    try:
        return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    except Exception as e:
        raise RuntimeError(f"Embedding model init failed: {str(e)}")