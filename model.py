import os
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
_client = None


def _get_client() -> genai.Client:
    """Return a cached Gemini API client using GEMINI_API_KEY."""
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY belum diatur. Set environment variable GEMINI_API_KEY "
                "atau buat file .env berisi GEMINI_API_KEY=your_api_key."
            )
        _client = genai.Client(api_key=api_key)
    return _client


def generate_response(query: str, prompt_type: str = "baseline") -> dict:
    """Generate a response from the Gemini foundation model and measure latency."""
    if prompt_type == "baseline":
        prompt = f"answer the question: {query}"
    elif prompt_type == "cot":
        prompt = (
            "Jawablah pertanyaan berikut dengan berpikir langkah demi langkah (step-by-step) "
            "sebelum memberikan kesimpulan akhir yang jelas.\n\n"
            f"Pertanyaan: {query}"
        )
    elif prompt_type == "structured":
        prompt = (
            "Jawablah pertanyaan berikut dalam format terstruktur:\n"
            "1. Definisi / Ringkasan Singkat\n"
            "2. Poin-Poin Utama\n"
            "3. Contoh atau Kesimpulan\n\n"
            f"Pertanyaan: {query}"
        )
    elif prompt_type == "few_shot":
        prompt = (
            "Jawablah pertanyaan berikut secara jelas, akurat, dan ringkas.\n\n"
            "Contoh 1:\n"
            "Pertanyaan: Apa itu machine learning?\n"
            "Jawaban: Machine learning adalah cabang kecerdasan buatan yang memungkinkan "
            "sistem belajar pola dari data tanpa diprogram secara eksplisit untuk setiap aturan.\n\n"
            "Contoh 2:\n"
            "Pertanyaan: Apa manfaat fotosintesis bagi tumbuhan?\n"
            "Jawaban: Fotosintesis menghasilkan glukosa sebagai sumber energi bagi tumbuhan "
            "sekaligus melepaskan oksigen ke atmosfer.\n\n"
            f"Pertanyaan: {query}\n"
            "Jawaban:"
        )
    else:
        raise ValueError(
            f"prompt_type '{prompt_type}' tidak didukung. "
            "Gunakan 'baseline', 'cot', 'structured', atau 'few_shot'."
        )

    client = _get_client()
    max_retries = 3
    last_error = None
    response = ""
    latency = 0.0

    for attempt in range(1, max_retries + 1):
        try:
            start = time.time()
            result = client.models.generate_content(
                model=DEFAULT_MODEL,
                contents=prompt,
            )
            latency = round(time.time() - start, 4)
            response = (result.text or "").strip()
            break
        except Exception as exc:
            last_error = exc
            err_msg = str(exc)
            is_transient = "503" in err_msg or "UNAVAILABLE" in err_msg or "429" in err_msg
            if is_transient and attempt < max_retries:
                wait_seconds = attempt * 3
                print(
                    f"  [Retry {attempt}/{max_retries - 1}] Model sibuk ({DEFAULT_MODEL}), "
                    f"menunggu {wait_seconds} detik..."
                )
                time.sleep(wait_seconds)
                continue
            raise
    else:
        raise last_error

    return {
        "query": query,
        "response": response,
        "latency": latency,
        "prompt_type": prompt_type,
    }
