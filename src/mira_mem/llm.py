"""One audited gateway for planning, image description, extraction and QA."""
import base64
import io
import json
import mimetypes
from hashlib import sha256
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import httpx
from PIL import Image
from .util import stable_id, parse_json
from .image_io import model_image


class ModelError(RuntimeError):
    pass


# Short calls normally finish in seconds (stored runs: planner <= 35 s, Reader <= 17 s). A provider that
# stalls beyond this is retried with the identical request instead of holding the question for minutes.
# Extraction legitimately runs longer and keeps the client's 120 s read timeout.
INTERACTIVE_TIMEOUT = {"planner": 40, "reader": 40, "image_description": 40, "session_title": 20}
# A long construction run reaches the provider through a proxy tunnel; a dropped connection is a
# transient transport failure, not a wrong answer, so retry it with a longer, capped backoff.
RETRY_DELAYS = (2, 5, 10, 20, 30, 45, 60)
RETRY_ATTEMPTS = len(RETRY_DELAYS) + 1


def encode_original_image(path, uri_limit=20 * 1024 * 1024):
    """Send a full-frame image with longest edge <=2048; never overwrite the source."""
    data = Path(path).read_bytes()
    original_hash = sha256(data).hexdigest()
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    info = {"path": str(path), "original_sha256": original_hash,
            "original_bytes": len(data), "reencoded": False}
    def uri(raw, content_type):
        return f"data:{content_type};base64," + base64.b64encode(raw).decode()
    encoded = uri(data, mime)
    with Image.open(io.BytesIO(data)) as opened:
        original = model_image(opened)
        resized = original.size != opened.size
        info.update({"dimensions": list(opened.size), "transport_dimensions": list(original.size),
                     "resized": resized})
        if resized or len(encoded) > uri_limit:
            for quality in (90, 85, 80, 75):
                buffer = io.BytesIO()
                original.save(buffer, format="JPEG", quality=quality, optimize=True,
                              exif=opened.info.get("exif", b""))
                data = buffer.getvalue()
                encoded = uri(data, "image/jpeg")
                if len(encoded) <= uri_limit:
                    info.update({"reencoded": True, "jpeg_quality": quality})
                    break
            else:
                raise ModelError("Full-frame image exceeds provider data-URI limit after re-encoding.")
    info.update({"transport_sha256": sha256(data).hexdigest(), "transport_bytes": len(data)})
    return encoded, info


class Gateway:
    def __init__(self, config, store, enable_thinking=False):
        """config: a model file path (llm.json or llm-models/<id>.json) or a model_registry configuration."""
        from .model_registry import read_config
        cfg = config if isinstance(config, dict) else read_config(config)
        self.model, self._key = cfg["model"], cfg["api_key"]
        self.model_id, self.provider = cfg.get("id"), cfg["provider"]
        self.json_mode, self.extra_body = cfg.get("json_mode", True), dict(cfg.get("extra_body") or {})
        # Qwen-family endpoints take a thinking switch; other providers only receive one when configured.
        self.thinking_flag = cfg.get("thinking") is not None or self.provider == "qwen" or (
            self.provider == "openai-compatible" and self.model.lower().startswith("qwen"))
        if cfg.get("thinking") is not None:
            enable_thinking = cfg["thinking"]
        parts = urlsplit(cfg["base_url"].rstrip("/"))
        path = parts.path.rstrip("/") or "/v1"
        if not path.endswith("/chat/completions"):
            path += "/chat/completions"
        self.url = urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))
        self.store, self.thinking = store, enable_thinking
        self._encoded_images = {}
        self.client = httpx.Client(timeout=httpx.Timeout(120, connect=15), follow_redirects=False)

    def _payload(self, system, content, stream, json_output, prompt_json):
        payload = {**self.extra_body, "model": self.model, "messages": [{"role": "system", "content": system},
                   {"role": "user", "content": content}], "stream": stream, "temperature": 0.0}
        if json_output and not prompt_json and self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.thinking_flag:
            payload["enable_thinking"] = self.thinking
        return payload

    def _content(self, prompt, image_path):
        content = prompt
        if image_path:
            content = [{"type": "text", "text": prompt}, {"type": "image", "path": str(image_path)}]
        signatures = []
        image_transport = []
        if isinstance(content, list):
            encoded = []
            for part in content:
                if part["type"] == "text":
                    encoded.append({"type": "text", "text": part["text"]})
                elif part["type"] == "image":
                    path = Path(part["path"])
                    key = (str(path), path.stat().st_size, path.stat().st_mtime_ns)
                    if key not in self._encoded_images:
                        self._encoded_images[key] = encode_original_image(path)
                    url, info = self._encoded_images[key]
                    signatures.append(info["transport_sha256"])
                    image_transport.append(info)
                    encoded.append({"type": "image_url", "image_url": {
                        "url": url}})
                else:
                    raise ValueError("Unsupported multimodal part")
            content = encoded
        return content, signatures, image_transport

    def complete(self, kind, system, prompt, *, image_path=None, json_output=True, fresh=False):
        content, signatures, image_transport = self._content(prompt, image_path)
        # This provider's Qwen 3.8 Flash JSON mode turns planner string arrays
        # into ID objects, so planner calls ask for JSON in the prompt and decode
        # normally; parsing and validation stay strict, under their own cache key.
        prompt_json = json_output and kind == "planner" and self.model.lower() == "qwen3.8-flash"
        request_key = stable_id("call_prompt_json_v1" if prompt_json else "call_unbounded_v2",
                                self.model, kind, system, prompt, signatures,
                                self.thinking, 0.0, json_output)
        cached = None if fresh else self.store.get("response", request_key)
        if cached:
            if cached.get("finish_reason") == "length":
                raise ModelError("Provider truncated the saved response; no local output cap was set.")
            return parse_json(cached["text"]) if json_output else cached["text"]
        payload = self._payload(system, content, False, json_output, prompt_json)
        start = time.perf_counter()
        for attempt in range(RETRY_ATTEMPTS):
            try:
                limit = INTERACTIVE_TIMEOUT.get(kind)
                r = self.client.post(self.url, headers={"Authorization": "Bearer " + self._key}, json=payload,
                                     **({"timeout": httpx.Timeout(limit, connect=15)} if limit else {}))
                if r.status_code in (429, 502, 503, 504) and attempt < RETRY_ATTEMPTS - 1:
                    self.store.log_call({"kind": kind, "request_key": request_key,
                                         "status": r.status_code, "attempt": attempt + 1})
                    time.sleep(RETRY_DELAYS[attempt])
                    continue
                if r.status_code != 200:
                    try:
                        detail = str(r.json().get("error", {}).get("message", ""))[:400]
                    except Exception:
                        detail = "Non-JSON error response"
                    raise ModelError(f"Model HTTP {r.status_code}: " + detail.replace(self._key, "[REDACTED]"))
                data = r.json()
                text = data["choices"][0]["message"].get("content") or ""
                finish = data["choices"][0].get("finish_reason")
                self.store.log_call({"kind": kind, "request_key": request_key, "model": self.model,
                                     "status": 200, "seconds": round(time.perf_counter() - start, 3),
                                     "usage": data.get("usage", {}), "finish_reason": finish,
                                     "image_transport": image_transport,
                                     "enable_thinking": self.thinking, "attempt": attempt + 1,
                                     "response_format": payload.get("response_format", {"type": "text"})})
                self.store.put("response", request_key, {"text": text, "kind": kind, "finish_reason": finish})
                if not text or finish == "length":
                    raise ModelError("Empty or provider-truncated response; no local output cap was set.")
                return parse_json(text) if json_output else text
            except httpx.RequestError as exc:
                self.store.log_call({"kind": kind, "request_key": request_key,
                                     "status": type(exc).__name__, "attempt": attempt + 1})
                if attempt == RETRY_ATTEMPTS - 1:
                    raise ModelError("Model transport failure: " + type(exc).__name__) from None
                time.sleep(RETRY_DELAYS[attempt])


    def stream(self, kind, system, prompt, *, image_path=None, json_output=True, on_chunk=None):
        """Stream one completion, calling on_chunk with each text delta and returning the full text.

        The reader is intentionally not served from the response cache: a live demo must
        stream even when a previous run stored the same request.
        """
        content, signatures, image_transport = self._content(prompt, image_path)
        prompt_json = json_output and kind == "planner" and self.model.lower() == "qwen3.8-flash"
        request_key = stable_id("call_prompt_json_v1" if prompt_json else "call_unbounded_v2",
                                self.model, kind, system, prompt, signatures,
                                self.thinking, 0.0, json_output)
        payload = self._payload(system, content, True, json_output, prompt_json)
        start = time.perf_counter()
        for attempt in range(RETRY_ATTEMPTS):
            parts = []
            try:
                limit = INTERACTIVE_TIMEOUT.get(kind)
                with self.client.stream(
                    "POST", self.url, headers={"Authorization": "Bearer " + self._key}, json=payload,
                    **({"timeout": httpx.Timeout(limit, connect=15)} if limit else {}),
                ) as response:
                    if response.status_code in (429, 502, 503, 504) and attempt < RETRY_ATTEMPTS - 1:
                        self.store.log_call({"kind": kind, "request_key": request_key,
                                             "status": response.status_code, "attempt": attempt + 1,
                                             "stream": True})
                        time.sleep(RETRY_DELAYS[attempt])
                        continue
                    if response.status_code != 200:
                        response.read()
                        try:
                            detail = str(json.loads(response.text).get("error", {}).get("message", ""))[:400]
                        except Exception:
                            detail = "Non-JSON error response"
                        raise ModelError(f"Model HTTP {response.status_code}: " + detail.replace(self._key, "[REDACTED]"))
                    usage, finish = None, None
                    for line in response.iter_lines():
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except ValueError:
                            continue
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        text = delta.get("content")
                        if isinstance(text, str) and text:
                            parts.append(text)
                            if on_chunk is not None:
                                on_chunk(text)
                        finish = choice.get("finish_reason") or finish
                    text = "".join(parts)
                    self.store.log_call({"kind": kind, "request_key": request_key, "model": self.model,
                                         "status": 200, "seconds": round(time.perf_counter() - start, 3),
                                         "usage": usage or {}, "finish_reason": finish,
                                         "image_transport": image_transport,
                                         "enable_thinking": self.thinking, "attempt": attempt + 1,
                                         "stream": True,
                                         "response_format": payload.get("response_format", {"type": "text"})})
                    if text:
                        self.store.put("response", request_key, {"text": text, "kind": kind, "finish_reason": finish})
                    if not text or finish == "length":
                        raise ModelError("Empty or provider-truncated response; no local output cap was set.")
                    return text
            except httpx.RequestError as exc:
                self.store.log_call({"kind": kind, "request_key": request_key,
                                     "status": type(exc).__name__, "attempt": attempt + 1, "stream": True})
                if parts or attempt == RETRY_ATTEMPTS - 1:
                    raise ModelError("Model transport failure: " + type(exc).__name__) from None
                time.sleep(RETRY_DELAYS[attempt])
        raise ModelError("Model request failed")
