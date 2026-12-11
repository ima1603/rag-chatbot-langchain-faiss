import re
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from models.embeddings import get_embedding_model

def load_scheme_data(file_path="data/schemes.txt"):
    with open(file_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    scheme_blocks = re.split(r"(?:^|\n)\d+\.\s*\n", raw_text)
    documents = []

    for block in scheme_blocks:
        if not block.strip():
            continue

        scheme = {}
        for field in [
            "scheme_name", "benefit", "eligibility", "category",
            "start_date", "application_details", "region", "source_url"
        ]:
            match = re.search(rf"{field}:\s*(.*?)(?=\n\w+:|\Z)", block, re.DOTALL)
            scheme[field] = match.group(1).strip() if match else "Not specified"

        content = f"""
📌 **Scheme Name**: {scheme['scheme_name']}
💰 **Benefit**: {scheme['benefit']}
🧾 **Eligibility**: {scheme['eligibility']}
🏷️ **Category**: {scheme['category']}
📅 **Start Date**: {scheme['start_date']}
📝 **Application Details**: {scheme['application_details']}
📍 **Region**: {scheme['region']}
🔗 **Source**: {scheme['source_url']}
"""
        documents.append(
            Document(
                page_content=content.strip(),
                metadata={
                    "scheme_name": scheme["scheme_name"],
                    "category": scheme["category"],
                    "region": scheme["region"],
                    "source_url": scheme["source_url"],
                },
            )
        )

    return documents

def create_vectorstore_from_documents(documents):
    embeddings = get_embedding_model()
    return FAISS.from_documents(documents, embeddings)

def create_vectorstore_from_text(texts):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    documents = [Document(page_content=text) for text in texts]
    split_docs = splitter.split_documents(documents)
    return create_vectorstore_from_documents(split_docs)


def _find_lexical_matches(vectorstore, query, limit=6):
    """Find scheme documents matching explicit category or scheme-name words in the query."""
    docstore_dict = getattr(getattr(vectorstore, "docstore", None), "_dict", None)
    if not docstore_dict:
        return []

    tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", query.lower()) if len(t) >= 2]
    stop_words = {
        "the", "for", "and", "scheme", "schemes", "category", "karnataka",
        "what", "how", "are", "who", "can", "get", "apply", "about", "tell",
        "me", "in", "of", "to", "is", "this", "that", "with", "from", "more",
        "explain", "latest", "released", "new",
    }
    key_tokens = [t for t in tokens if t not in stop_words]
    if not key_tokens:
        return []

    scored = []
    for doc in docstore_dict.values():
        meta = doc.metadata or {}
        cat_text = str(meta.get("category", "")).lower()
        name_text = str(meta.get("scheme_name", "")).lower()
        hits = sum(2 for t in key_tokens if re.search(rf"\b{re.escape(t)}\b", cat_text))
        hits += sum(
            1 for t in key_tokens
            if len(t) >= 3 and re.search(rf"\b{re.escape(t)}\b", name_text)
        )
        if hits > 0:
            scored.append((hits, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:limit]]


def retrieve_relevant_chunks_with_scores(vectorstore, query, k=6):
    """Retrieve relevant scheme documents using vector similarity + lexical category/name matches."""
    vector_results = vectorstore.similarity_search_with_score(query, k=k)
    best_score = float(vector_results[0][1]) if vector_results else float("inf")

    lexical_docs = _find_lexical_matches(vectorstore, query, limit=k)
    if lexical_docs:
        best_score = min(best_score, 0.5)

    combined = []
    seen = set()
    for doc in lexical_docs + [d for d, _ in vector_results]:
        key = doc.page_content
        if key not in seen:
            seen.add(key)
            combined.append(doc)
        if len(combined) >= k:
            break

    return combined, best_score


def retrieve_relevant_chunks(vectorstore, query, k=6):
    docs, _ = retrieve_relevant_chunks_with_scores(vectorstore, query, k=k)
    return docs
