"""Qwen3-VL-Embedding-8B: one 4096-d space for retrieval text and images.

Replaces the split Long-CLIP + text-API pair of the legacy backend. The model is loaded in the
calling process on its single authorized GPU; vectors keep the same persistent cache markers the
legacy backends used, so a memory either has all of its vectors in this space or none.
"""
import hashlib
from pathlib import Path

import numpy as np

from .util import stable_id


class QwenVLEmbedding:
    dim = 4096
    model = "qwen3-vl-embedding-8b"
    name = "qwen3-vl-embedding-8b"

    def __init__(self, model_path, store, device="cuda:0", batch_size=4, max_length=8192):
        import torch
        from transformers.modeling_outputs import ModelOutput
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLConfig, Qwen3VLModel, Qwen3VLPreTrainedModel)
        from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

        class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
            _checkpoint_conversion_mapping = {}
            accepts_loss_kwargs = False
            config: Qwen3VLConfig

            def __init__(self, config):
                super().__init__(config)
                self.model = Qwen3VLModel(config)
                self.post_init()

            def get_input_embeddings(self):
                return self.model.get_input_embeddings()

            def set_input_embeddings(self, value):
                self.model.set_input_embeddings(value)

            def get_decoder(self):
                return self.model.get_decoder()

            def set_decoder(self, decoder):
                self.model.set_decoder(decoder)

            @property
            def language_model(self):
                return self.model.language_model

            @property
            def visual(self):
                return self.model.visual

            def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                        past_key_values=None, inputs_embeds=None, pixel_values=None,
                        pixel_values_videos=None, image_grid_thw=None, video_grid_thw=None,
                        cache_position=None, logits_to_keep=0, **kwargs):
                outputs = self.model(
                    input_ids=input_ids, pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos, image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw, position_ids=position_ids,
                    attention_mask=attention_mask, past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds, cache_position=cache_position, **kwargs)
                return ModelOutput(last_hidden_state=outputs.last_hidden_state,
                                   attention_mask=attention_mask)

        if device.startswith("cuda") and torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible, authorized GPU.")
        self.torch, self.device, self.store = torch, device, store
        self.batch_size, self.max_length = batch_size, max_length
        self.net = Qwen3VLForEmbedding.from_pretrained(
            str(model_path), torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": device}).eval()
        self.processor = Qwen3VLProcessor.from_pretrained(str(model_path), padding_side="right")
        self.version = "qwen3-vl-embedding-8b-v1"
        self.stats = {"text_batches": 0, "image_batches": 0, "cache_hits": 0, "vectors": 0}
        self.hot = {}

    def _cached(self, key):
        value = self.hot.get(key)
        if value is None:
            value = self.store.vector(key)
        if value is not None:
            self.stats["cache_hits"] += 1
        return value

    def _save(self, key, vec):
        vec = np.asarray(vec, np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1e-12)
        self.hot[key] = vec
        self.store.save_vector(key, vec)
        self.stats["vectors"] += 1
        return vec

    def _embed(self, items):
        """items: [{'text': str} | {'image': path}] -> normalized float32 vectors."""
        from PIL import Image
        torch = self.torch
        conversations, opened, pixels = [], [], []
        for item in items:
            content = []
            if item.get("image"):
                image = Image.open(item["image"]).convert("RGB")
                opened.append(image)
                pixels.append(image)
                content.append({"type": "image", "image": image})
            if item.get("text"):
                content.append({"type": "text", "text": item["text"]})
            conversations.append([
                {"role": "system", "content": [{"type": "text", "text": "Represent the user's input."}]},
                {"role": "user", "content": content or [{"type": "text", "text": "NULL"}]}])
        try:
            texts = self.processor.apply_chat_template(conversations, add_generation_prompt=True,
                                                       tokenize=False)
            inputs = self.processor(text=texts, images=pixels or None, padding=True,
                                    truncation=True, max_length=self.max_length,
                                    return_tensors="pt")
            inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            with torch.inference_mode():
                hidden = self.net(**inputs).last_hidden_state
            mask = inputs["attention_mask"]
            last = mask.flip(dims=[1]).argmax(dim=1)
            columns = mask.shape[1] - last - 1
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            vectors = hidden[rows, columns].float()
            vectors = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            if vectors.shape != (len(items), self.dim):
                raise ValueError(f"Embedding shape {tuple(vectors.shape)} is not ({len(items)}, {self.dim})")
            return vectors.cpu().numpy()
        finally:
            for image in opened:
                image.close()

    def text(self, texts):
        if not texts:
            return np.empty((0, self.dim), np.float32)
        keys = [stable_id("emb", self.version, "text", text) for text in texts]
        result = [self._cached(key) for key in keys]
        missing = {}
        for index, (key, text, vector) in enumerate(zip(keys, texts, result)):
            if vector is None:
                missing.setdefault(key, {"text": text, "indices": []})["indices"].append(index)
        pending = list(missing.items())
        for start in range(0, len(pending), self.batch_size):
            chunk = pending[start:start + self.batch_size]
            vectors = self._embed([{"text": entry["text"]} for _, entry in chunk])
            self.stats["text_batches"] += 1
            for (key, entry), vector in zip(chunk, vectors):
                saved = self._save(key, vector)
                for index in entry["indices"]:
                    result[index] = saved
        if any(vector is None for vector in result):
            raise RuntimeError("Text embedding left inputs unresolved")
        return np.stack(result)

    def visual_text(self, texts):
        return self.text(texts)

    def image(self, paths):
        if not paths:
            return np.empty((0, self.dim), np.float32)
        result, pending = [], []
        for path in paths:
            signature = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            key = stable_id("emb", self.version, "image-max2048-v2", signature)
            vector = self._cached(key)
            if vector is not None:
                result.append((key, None, vector))
            else:
                result.append((key, path, None))
                pending.append((key, path))
        for start in range(0, len(pending), self.batch_size):
            chunk = pending[start:start + self.batch_size]
            vectors = self._embed([{"image": path} for _, path in chunk])
            self.stats["image_batches"] += 1
            saved = {key: self._save(key, vector) for (key, _), vector in zip(chunk, vectors)}
            result = [(key, path, saved.get(key, vector)) for key, path, vector in result]
        if any(vector is None for _, _, vector in result):
            raise RuntimeError("Image embedding left inputs unresolved")
        return np.stack([vector for _, _, vector in result])