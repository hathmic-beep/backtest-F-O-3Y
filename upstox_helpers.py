import os


def get_auth_headers() -> dict:
    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing UPSTOX_ACCESS_TOKEN environment variable.")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }
