"""Chat models the console can use.

`llm.json` is always the default model (it also names the text-embedding endpoint, which never changes
with the chat model). Every other model is one JSON file in `llm-models/`; its file name without `.json`
is the model's ID. The folder is read on every request, so adding, editing or deleting a file takes
effect at the next refresh, without restarting anything.

A model file:

    {"name": "Qwen 3.7 Plus",          optional display name
     "model": "qwen3.7-plus",          required: the provider's model name
     "base-url": "https://.../v1",     required: OpenAI-compatible endpoint (base_url is also accepted)
     "api-key": "...",                 required, or "api-key-env": "ENV_VARIABLE_NAME"
     "vision": true,                   optional, default true; MIRA-MEM sends images to every chat call
     "json-mode": true,                optional, default true; false omits response_format
     "thinking": false,                optional; whether a thinking flag is sent and its value
     "extra-body": {}}                 optional: provider-specific request fields

The provider is recognised from the endpoint's host, and decides which provider-specific request fields
are sent (Qwen-family endpoints take `enable_thinking`; others never receive it unless asked).
"""
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

DIRECTORY = "llm-models"
DEFAULT_ID = "default"
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
ALIASES = {"base-url": ("base-url", "base_url", "baseURL", "api_base", "endpoint"),
           "api-key": ("api-key", "api_key", "apiKey"),
           "api-key-env": ("api-key-env", "api_key_env"),
           "json-mode": ("json-mode", "json_mode"),
           "extra-body": ("extra-body", "extra_body")}
# Host fragment -> (provider ID, label). The first match wins.
PROVIDERS = (
    (("dashscope", "aliyuncs", "qianwen", "bailian"), "qwen", "Qwen (Alibaba Cloud)"),
    (("api.openai.com",), "openai", "OpenAI"),
    (("openai.azure.com",), "azure", "Azure OpenAI"),
    (("api.deepseek.com",), "deepseek", "DeepSeek"),
    (("api.anthropic.com",), "anthropic", "Anthropic"),
    (("generativelanguage.googleapis.com",), "google", "Google"),
    (("openrouter.ai",), "openrouter", "OpenRouter"),
    (("siliconflow",), "siliconflow", "SiliconFlow"),
    (("moonshot",), "moonshot", "Moonshot"),
    (("bigmodel.cn", "zhipu"), "zhipu", "Zhipu"),
    (("volces.com", "volcengine"), "volcengine", "Volcengine Ark"),
    (("hunyuan", "tencentcloudapi"), "hunyuan", "Tencent Hunyuan"),
    (("minimax",), "minimax", "MiniMax"),
    (("api.x.ai",), "xai", "xAI"),
    (("api.mistral.ai",), "mistral", "Mistral"),
    (("api.groq.com",), "groq", "Groq"),
    (("together",), "together", "Together"),
    (("localhost", "127.0.0.1", "0.0.0.0"), "local", "Local server"),
)


def _field(raw, key):
    for name in ALIASES.get(key, (key,)):
        if name in raw:
            return raw[name]
    return None


def provider(base_url, model=""):
    """(provider ID, label) recognised from the endpoint host."""
    host = (urlsplit(base_url).hostname or "").lower()
    for fragments, key, label in PROVIDERS:
        if any(fragment in host for fragment in fragments):
            return key, label
    return "openai-compatible", host or "OpenAI-compatible"


def read_config(path, name=None):
    """A normalised configuration; ValueError names what is wrong (never the key)."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ValueError(f"{path.name} does not exist") from None
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name} is not valid JSON ({type(error).__name__})") from None
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name} must hold one JSON object")
    model, base_url = raw.get("model"), _field(raw, "base-url")
    key, key_env = _field(raw, "api-key"), _field(raw, "api-key-env")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"{path.name} needs a model name")
    if not isinstance(base_url, str) or not base_url.strip().startswith(("http://", "https://")):
        raise ValueError(f"{path.name} needs an http(s) base-url")
    if (not isinstance(key, str) or not key.strip()) and isinstance(key_env, str) and key_env.strip():
        key = os.environ.get(key_env.strip(), "")
        if not key.strip():
            raise ValueError(f"{path.name}: environment variable {key_env.strip()} is not set")
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"{path.name} needs an api-key or api-key-env")
    extra = _field(raw, "extra-body")
    if extra is not None and not isinstance(extra, dict):
        raise ValueError(f"{path.name}: extra-body must be a JSON object")
    flags = {}
    for flag, default in (("vision", True), ("json-mode", True)):
        value = _field(raw, flag)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{path.name}: {flag} must be true or false")
        flags[flag] = default if value is None else value
    thinking = raw.get("thinking")
    if thinking is not None and not isinstance(thinking, bool):
        raise ValueError(f"{path.name}: thinking must be true or false")
    label = raw.get("name")
    base_url = base_url.strip()
    kind, provider_label = provider(base_url, model)
    return {"id": name, "name": label.strip() if isinstance(label, str) and label.strip() else model.strip(),
            "model": model.strip(), "base_url": base_url, "api_key": key.strip(),
            "provider": kind, "provider_label": provider_label,
            "vision": flags["vision"], "json_mode": flags["json-mode"], "thinking": thinking,
            "extra_body": extra or {}}


def _files(root):
    folder = Path(root) / DIRECTORY
    if not folder.is_dir():
        return []
    return sorted((path for path in folder.glob("*.json") if path.is_file()), key=lambda p: p.name.casefold())


def available(root):
    """Every configured model, default first, as the console may show it: no keys, no endpoints."""
    entries = []
    candidates = [(DEFAULT_ID, Path(root) / "llm.json")]
    for path in _files(root):
        candidates.append((path.stem, path))
    for model_id, path in candidates:
        entry = {"id": model_id, "default": model_id == DEFAULT_ID,
                 "file": "llm.json" if model_id == DEFAULT_ID else f"{DIRECTORY}/{path.name}"}
        try:
            if model_id != DEFAULT_ID and (model_id == DEFAULT_ID.casefold() or not MODEL_ID.fullmatch(model_id)):
                raise ValueError(f"{path.name}: rename the file (letters, digits, '.', '_' or '-'; not 'default')")
            config = read_config(path, model_id)
            entry.update(name=config["name"], model=config["model"], provider=config["provider"],
                         provider_label=config["provider_label"], vision=config["vision"],
                         status="ok" if config["vision"] else "unsupported",
                         error=None if config["vision"] else "No image input (\"vision\": false); MIRA-MEM sends images to its planner and reader")
        except ValueError as error:
            entry.update(name=model_id, status="invalid", error=str(error))
        entries.append(entry)
    return entries


def resolve(root, model_id=None):
    """The configuration a chat call uses. ValueError when the model is unknown, invalid or unusable."""
    model_id = model_id or DEFAULT_ID
    if not isinstance(model_id, str) or not MODEL_ID.fullmatch(model_id):
        raise ValueError("Unknown chat model")
    path = Path(root) / ("llm.json" if model_id == DEFAULT_ID else f"{DIRECTORY}/{model_id}.json")
    if model_id != DEFAULT_ID and not path.is_file():
        raise ValueError(f"The chat model {model_id} is no longer configured. Refresh the model list")
    config = read_config(path, model_id)
    if not config["vision"]:
        raise ValueError(f"{config['name']} is configured without image input, which MIRA-MEM needs")
    return config


def memory_model(directory):
    """The model a memory uses when a request names none (console.json `model`)."""
    try:
        value = json.loads((Path(directory) / "console.json").read_text()).get("model")
    except (OSError, ValueError):
        value = None
    return value if isinstance(value, str) and MODEL_ID.fullmatch(value) else DEFAULT_ID


def resolve_for_memory(root, directory):
    """The memory's own model, or the default one when that model has since been removed or broken."""
    try:
        return resolve(root, memory_model(directory))
    except ValueError:
        return resolve(root, DEFAULT_ID)
