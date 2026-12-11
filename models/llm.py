import time
import requests
from config.config import GEMINI_API_KEY, GEMINI_MODEL_NAME

FALLBACK_GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-flash-latest",
    "gemini-3.1-flash-lite",
]
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _candidate_models():
    models = []
    for name in [GEMINI_MODEL_NAME, *FALLBACK_GEMINI_MODELS]:
        if name and name not in models:
            models.append(name)
    return models


def get_gemini_flash_model():
    """Return a callable Gemini Flash model using HTTP API with automatic model fallback."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing. Please set it in your .env file or Streamlit Secrets.")

    def chat(prompt: str) -> str:
        headers = {
            "Content-Type": "application/json",
            "X-goog-api-key": GEMINI_API_KEY,
        }
        payload = {
            "contents": [
                {
                    "parts": [{"text": prompt}]
                }
            ],
            "generationConfig": {
                "maxOutputTokens": 8192,
            },
        }

        last_error = "No Gemini models available."
        for model_name in _candidate_models():
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            for attempt in range(2):
                data = {}
                try:
                    response = requests.post(url, headers=headers, json=payload, timeout=(10, 60))
                    if response.status_code in RETRYABLE_STATUS_CODES:
                        last_error = f"{response.status_code} Server Error for {model_name}"
                        if attempt == 0:
                            time.sleep(1)
                            continue
                        break
                    if response.status_code == 404:
                        last_error = f"404 Model Not Found: {model_name}"
                        break
                    response.raise_for_status()
                    data = response.json()
                    parts = data["candidates"][0]["content"]["parts"]
                    text_parts = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
                    if not text_parts:
                        text_parts = [p.get("text", "") for p in parts if p.get("text")]
                    text = "".join(text_parts).strip()
                    if not text:
                        raise KeyError("Empty text in Gemini response")
                    return text
                except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                    last_error = str(e)
                    if attempt == 0:
                        time.sleep(1)
                        continue
                    break
                except requests.exceptions.RequestException as e:
                    raise RuntimeError(f"Gemini API request failed: {str(e)}")
                except (KeyError, IndexError, ValueError):
                    last_error = f"Unexpected Gemini response format from {model_name}: {data}"
                    break

        raise RuntimeError(f"Gemini API request failed: {last_error}")

    return chat