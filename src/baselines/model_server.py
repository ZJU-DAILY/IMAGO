"""MIRA-MEM's models behind one OpenAI-compatible endpoint, for baseline memory methods that run in their own
environments: python -m baselines.model_server --port PORT --cache PATH [--device cpu].

  /v1/chat/completions  the llm.json chat model, whatever model the caller names, with MIRA-MEM's thinking setting
  /v1/embeddings        model "mira-text-embedding": MIRA-MEM's text embedding (Settings.text_embedding_model, 1024-d)
                        model "mira-clip": Long-CLIP-B (512-d) for text, or for an image given as a data/file URL,
                        either as `input` or in the chat-style `messages` some embedding servers accept
The API key stays here; callers use any key. A chat request that fails on the way upstream (a dropped connection,
a timeout, 429 or 5xx) is retried with backoff before the caller sees an error. Vectors are cached in a VectorCache file. Every request is logged as one
JSON line (--usage-log): the model the caller named, the model that served it, and the upstream token usage.
"""
import argparse
import asyncio
import base64
import json
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

ROOT = Path(__file__).resolve().parents[2]
TEXT_MODEL, CLIP_MODEL = "mira-text-embedding", "mira-clip"


def image_path(url):
    """(file path, whether it is a temporary file) for an image given as a data URL, a file URL or a local path; a
    data URL is decoded to a temporary file, which the caller removes."""
    if url.startswith("data:"):
        header, _, payload = url.partition(",")
        handle, path = tempfile.mkstemp(prefix="mira-gateway-", suffix=".png" if "png" in header else ".jpg")
        with open(handle, "wb") as file:
            file.write(base64.b64decode(payload))
        return path, True
    if url.startswith("file://"):
        return urlsplit(url).path, False
    if Path(url).is_file():
        return url, False
    raise HTTPException(400, "Images must be data URLs, file URLs or local paths")


def items_of(body):
    """The embedding inputs as ("text" | "image", value) pairs."""
    if "messages" in body:
        parts = []
        for message in body["messages"]:
            content = message.get("content")
            for part in [content] if isinstance(content, str) else content or []:
                if isinstance(part, str):
                    parts.append(("text", part))
                elif part.get("type") == "text":
                    parts.append(("text", part["text"]))
                elif part.get("type") in ("image_url", "image"):
                    url = part.get("image_url") or part.get("url") or part.get("image")
                    parts.append(("image", url["url"] if isinstance(url, dict) else url))
        images = [p for p in parts if p[0] == "image"]
        # One embedding per request, as chat-style embedding servers return: the image when there is one.
        return images[:1] or [("text", " ".join(v for _, v in parts))]
    inputs = body.get("input")
    inputs = [inputs] if isinstance(inputs, (str, dict)) else inputs or []
    out = []
    for value in inputs:
        if isinstance(value, dict):
            out.append(("image", value.get("image") or value.get("url")) if (value.get("image") or value.get("url")) else ("text", value.get("text", "")))
        elif isinstance(value, str) and (value.startswith("data:image") or value.startswith("file://")):
            out.append(("image", value))
        else:
            out.append(("text", value))
    return out


def create_app(models, llm_config, thinking, transport=None, usage_log=None, retry_delay=2.0):
    cfg = json.loads(Path(llm_config).read_text(encoding="utf-8-sig"))
    from .omni import api_root
    chat_url, key, model = api_root(cfg["base-url"]) + "/chat/completions", cfg["api-key"].strip(), cfg["model"].strip()
    client = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=15), transport=transport)
    app = FastAPI()

    async def post(body, headers, attempts=5):
        """The upstream reply, retried on transient failures; the last failure as a 502 for the caller."""
        for attempt in range(attempts):
            try:
                upstream = await client.post(chat_url, json=body, headers=headers)
                if upstream.status_code != 429 and upstream.status_code < 500:
                    return upstream
                failure = f"upstream returned {upstream.status_code}"
            except httpx.TransportError as error:
                upstream, failure = None, f"{type(error).__name__}: {error}"
            if attempt + 1 < attempts:
                await asyncio.sleep(min(2 ** attempt * retry_delay, 30))
        if upstream is not None:
            return upstream
        return httpx.Response(502, json={"error": {"message": f"The chat model could not be reached ({failure})", "type": "upstream_error"}})

    def record(request, **values):
        if usage_log:
            entry = {"time": round(time.time(), 3), "client": request.headers.get("user-agent", "")[:60], **values}
            with open(usage_log, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": [{"id": name, "object": "model"} for name in (model, TEXT_MODEL, CLIP_MODEL)]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        requested, body["model"] = body.get("model"), model
        if model.lower().startswith("qwen"):
            body["enable_thinking"] = thinking
        headers = {"Authorization": f"Bearer {key}"}
        images = sum(1 for message in body.get("messages") or [] if isinstance(message.get("content"), list)
                     for part in message["content"] if isinstance(part, dict) and part.get("type") == "image_url")
        if body.get("stream"):
            record(request, endpoint="chat", requested=requested, served=model, images=images, stream=True)
            upstream = await client.send(client.build_request("POST", chat_url, json=body, headers=headers), stream=True)
            return StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code,
                                     media_type=upstream.headers.get("content-type", "text/event-stream"))
        upstream = await post(body, headers)
        try:
            answer = upstream.json()
            usage, served = answer.get("usage") or {}, answer.get("model") or model
        except ValueError:
            usage, served = {}, model
        record(request, endpoint="chat", requested=requested, served=served, status=upstream.status_code, images=images,
               prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
        return Response(upstream.content, status_code=upstream.status_code, media_type=upstream.headers.get("content-type", "application/json"))

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        body = await request.json()
        name, items = body.get("model") or TEXT_MODEL, items_of(body)
        if not items:
            raise HTTPException(400, "No input to embed")
        if CLIP_MODEL in name:
            vectors = []
            for kind, value in items:
                if kind != "image":
                    vectors.append(models.clip.text([value])[0])
                    continue
                path, temporary = image_path(value)
                try:
                    vectors.append(models.clip.image([path])[0])
                finally:
                    if temporary:                   # the vector cache is keyed by content
                        Path(path).unlink(missing_ok=True)
        else:
            if any(kind == "image" for kind, _ in items):
                raise HTTPException(400, f"{TEXT_MODEL} embeds text; use {CLIP_MODEL} for images")
            vectors = list(models.text_encoder.text([v for _, v in items]))
        encode = body.get("encoding_format") == "base64"
        data = [{"object": "embedding", "index": i,
                 "embedding": base64.b64encode(np.asarray(v, dtype="<f4").tobytes()).decode() if encode else np.asarray(v, dtype=float).tolist()}
                for i, v in enumerate(vectors)]
        record(request, endpoint="embeddings", requested=name, served="LongCLIP-B" if CLIP_MODEL in name else getattr(models.text_encoder, "model", TEXT_MODEL),
               inputs=len(items), images=sum(1 for kind, _ in items if kind == "image"), dim=len(data[0]["embedding"]) if not encode else None)
        return JSONResponse({"object": "list", "data": data, "model": name, "usage": {"prompt_tokens": 0, "total_tokens": 0}})

    return app


def main():
    parser = argparse.ArgumentParser(prog="python -m baselines.model_server")
    parser.add_argument("--port", type=int, default=8721)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/console-memories/gateway/vectors.sqlite3")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--llm-config", type=Path, default=ROOT / "llm.json")
    parser.add_argument("--usage-log", type=Path, default=ROOT / "runs/console-memories/gateway/usage.jsonl")
    args = parser.parse_args()
    import uvicorn
    from mira_mem.config import Settings
    from .omni import MiraModels
    models = MiraModels.load(args.cache, llm_config=args.llm_config, device=args.device)
    uvicorn.run(create_app(models, args.llm_config, Settings().enable_thinking, usage_log=args.usage_log), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
