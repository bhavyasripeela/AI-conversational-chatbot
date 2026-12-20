import os
import random
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

RETRYABLE_STATUS_CODES = {429, 500, 503, 504}
DEFAULT_MODEL = "gemini-3.8-flash"
REQUEST_TIMEOUT_MS = 60_000  # 60 seconds


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

    # Disable SDK auto-retries so our explicit loop controls backoff and logging.
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def generate_with_retry(
    client: genai.Client,
    model: str,
    contents,
    max_attempts: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 16.0,
):
    for attempt in range(1, max_attempts + 1):
        try:
            return client.models.generate_content(model=model, contents=contents)
        except errors.APIError as exc:
            status_code = exc.code
            if status_code in RETRYABLE_STATUS_CODES and attempt < max_attempts:
                delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
                delay += random.uniform(0, 0.5)
                print(
                    f"   Attempt {attempt}/{max_attempts} failed "
                    f"({status_code} {exc.status}). Retrying in {delay:.1f}s...",
                    flush=True,
                )
                time.sleep(delay)
                continue
            raise
        except Exception as exc:
            # Handle transient network/timeout errors at the transport layer.
            if attempt < max_attempts and any(
                token in type(exc).__name__.lower() for token in ("timeout", "connect")
            ):
                delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
                delay += random.uniform(0, 0.5)
                print(
                    f"   Attempt {attempt}/{max_attempts} failed "
                    f"({type(exc).__name__}). Retrying in {delay:.1f}s...",
                    flush=True,
                )
                time.sleep(delay)
                continue
            raise


def main():
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    print(f"1. Initializing Gemini (model={model})...", flush=True)

    try:
        client = get_client()
    except ValueError as exc:
        print(f"Configuration error: {exc}", flush=True)
        return

    print("2. Sending request...", flush=True)

    try:
        response = generate_with_retry(
            client=client,
            model=model,
            contents="Say hello in one sentence.",
        )
        print("3. Response received!", flush=True)
        print(response.text or "(Empty response)")
    except errors.APIError as exc:
        print(f"3. API error ({exc.code} {exc.status}): {exc.message}", flush=True)
    except Exception as exc:
        print(f"3. Request failed ({type(exc).__name__}): {exc}", flush=True)


if __name__ == "__main__":
    main()