"""Shared Long-CLIP-B text/image space; persistent normalized feature cache."""
import hashlib
from pathlib import Path
import numpy as np
from .util import stable_id
from .image_io import model_image


class LongCLIP:
    dim = 512

    def __init__(self, checkpoint: Path, store, device="cuda:0"):
        import torch
        from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode
        from ._vendor.longclip.model_longclip import build_model
        from ._vendor.longclip.simple_tokenizer import SimpleTokenizer
        if device.startswith("cuda") and torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible, authorized GPU.")
        self.torch, self.device, self.store = torch, device, store
        self.model = build_model(torch.load(checkpoint, map_location="cpu", weights_only=True),
                                 load_from_clip=False).eval().to(device)
        if device == "cpu":
            self.model.float()
        self.tokenizer = SimpleTokenizer()
        self.context_length = int(self.model.positional_embedding.shape[0])
        self.preprocess = Compose([
            Resize(self.model.visual.input_resolution, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(self.model.visual.input_resolution), ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])
        self.version = "longclip-B-ca2face3716d6047-v1"
        self.stats = {"text_batches": 0, "image_batches": 0, "cache_hits": 0, "long_text_chunks": 0}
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
        return vec

    def text(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), np.float32)
        keys = [stable_id("emb", self.version, "text", t) for t in texts]
        result = [self._cached(k) for k in keys]
        missing = {}
        for i, (key, text, vec) in enumerate(zip(keys, texts, result)):
            if vec is None:
                missing.setdefault(key, {"text": text, "indices": []})["indices"].append(i)
        if missing:
            torch = self.torch
            sot = self.tokenizer.encoder["<|startoftext|>"]
            eot = self.tokenizer.encoder["<|endoftext|>"]
            chunks, owners = [], []
            for key, entry in missing.items():
                tokens = self.tokenizer.encode(entry["text"] or "empty")
                parts = [tokens[i:i + self.context_length - 2]
                         for i in range(0, len(tokens), self.context_length - 2)] or [[]]
                self.stats["long_text_chunks"] += max(0, len(parts) - 1)
                for part in parts:
                    chunks.append([sot] + part + [eot])
                    owners.append(key)
            vectors = {}
            with torch.inference_mode():
                for offset in range(0, len(chunks), 32):
                    group = chunks[offset:offset + 32]
                    batch = torch.zeros((len(group), self.context_length), dtype=torch.long, device=self.device)
                    for row, ids in enumerate(group):
                        batch[row, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                    features = self.model.encode_text(batch).float()
                    features /= features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    self.stats["text_batches"] += 1
                    for key, vec in zip(owners[offset:offset + 32], features.cpu().numpy()):
                        vectors.setdefault(key, []).append(vec)
            for key, entry in missing.items():
                vec = self._save(key, np.mean(vectors[key], axis=0))
                for i in entry["indices"]:
                    result[i] = vec
        return np.stack(result)

    def image(self, paths: list[str]) -> np.ndarray:
        from PIL import Image
        result = []
        for path in paths:
            signature = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            key = stable_id("emb", self.version, "image-max2048-v2", signature)
            vec = self._cached(key)
            if vec is None:
                with Image.open(path) as im:
                    batch = self.preprocess(model_image(im)).unsqueeze(0).to(self.device)
                with self.torch.inference_mode():
                    vec = self.model.encode_image(batch).float()[0].cpu().numpy()
                vec = self._save(key, vec)
                self.stats["image_batches"] += 1
            result.append(vec)
        return np.stack(result) if result else np.empty((0, self.dim), np.float32)

