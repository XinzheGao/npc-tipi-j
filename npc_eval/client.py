"""Only the explicit live commands construct a network client."""
import getpass
import http.client
import json
import os
import re
import sys

from .core import require

MODEL = "deepseek-flash"


def read_key():
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        require(sys.stdin.isatty(), "Set DEEPSEEK_API_KEY in this process")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                key = getpass.getpass("DeepSeek API key (hidden): ").strip()
            except getpass.GetPassWarning:
                raise ValueError("No secure terminal available") from None
    require(key and key.isascii() and key.isprintable() and " " not in key,
            "Missing or invalid API key")
    return key


class DeepSeek:
    def __init__(self):
        self._key = None

    def __call__(self, prompt, limit):
        if self._key is None:
            self._key = read_key()
        require(self._key not in prompt, "Credential detected in input")
        body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                "thinking": {"type": "disabled"}, "max_tokens": limit,
                "temperature": 0.7 if limit == 8192 else 0}
        # Fixed HTTPS origin. Do not follow redirects, log headers, or store raw responses.
        conn = http.client.HTTPSConnection("api.deepseek.com", timeout=240)
        try:
            conn.request("POST", "/chat/completions", json.dumps(body).encode(),
                         {"Content-Type": "application/json", "Authorization": "Bearer " + self._key})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"DeepSeek returned HTTP {response.status}. Check access and quota.")
            payload = json.loads(response.read())
            require(str(payload.get("model", "")).startswith("deepseek"), "Unexpected model")
            item = payload["choices"][0]
            require(item["finish_reason"] == "stop", "Incomplete model output")
            content = item["message"]["content"]
            value = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", content.strip()))
            require(self._key not in json.dumps(value, ensure_ascii=False), "Unsafe output")
            return value
        except (KeyError, TypeError, IndexError, AttributeError, json.JSONDecodeError,
                OSError, http.client.HTTPException, UnicodeError):
            raise RuntimeError("Invalid or interrupted response. Rerun to resume.") from None
        finally:
            conn.close()
