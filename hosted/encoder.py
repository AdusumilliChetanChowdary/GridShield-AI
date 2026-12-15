"""Inference-only MiniLM for a small CPU host. The research pipeline still uses Torch."""
import json
import numpy as np
from scipy.special import erf, softmax
from safetensors import safe_open
from tokenizers import Tokenizer
from src.minilm_service import MiniLMService, MODEL_DIR, INTENT_TEMPLATES, canonicalize_for_embedding
from src.model_runtime import require_trained_hybrid
from src.detector import HybridCommandDetector


class Encoder:
    """One unpadded sentence per pass. Use the bundled FP32 parameters without quantization."""
    def __init__(self, root):
        cfg = json.loads((root / "config.json").read_bytes())
        if (cfg["model_type"], cfg["num_hidden_layers"], cfg["hidden_size"],
                cfg["num_attention_heads"], cfg["hidden_act"]) != ("bert", 6, 384, 12, "gelu"):
            raise ValueError("Unexpected encoder architecture.")
        self.epsilon = np.float32(cfg["layer_norm_eps"])
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=cfg["max_position_embeddings"])
        with safe_open(str(root / "model.safetensors"), framework="numpy") as f:
            self.w = {k:f.get_tensor(k) for k in f.keys() if not k.startswith("pooler.")}

    def norm(self, x, key):
        delta = x - x.mean(axis=-1, keepdims=True)
        scale = np.sqrt(np.mean(delta * delta, axis=-1, keepdims=True) + self.epsilon)
        return delta / scale * self.w[key + ".weight"] + self.w[key + ".bias"]

    def dense(self, x, key):
        return x @ self.w[key + ".weight"].T + self.w[key + ".bias"]

    def embed(self, text):
        ids = self.tokenizer.encode(text.strip()).ids
        n = len(ids)
        word = self.w["embeddings.word_embeddings.weight"][ids]
        x = self.norm(word + self.w["embeddings.token_type_embeddings.weight"][0] +
                      self.w["embeddings.position_embeddings.weight"][:n], "embeddings.LayerNorm")
        for i in range(6):
            block = f"encoder.layer.{i}."
            q, k, v = (self.dense(x, block + "attention.self." + projection)
                       .reshape(n, 12, 32).transpose(1, 0, 2) for projection in ("query","key","value"))
            attention = softmax((q @ k.transpose(0,2,1)) / np.float32(32**0.5), axis=-1)
            context = (attention @ v).transpose(1,0,2).reshape(n,384)
            x = self.norm(x + self.dense(context, block + "attention.output.dense"),
                          block + "attention.output.LayerNorm")
            h = self.dense(x, block + "intermediate.dense")
            gelu = h * np.float32(.5) * (1 + erf(h / np.float32(2**.5)))
            x = self.norm(x + self.dense(gelu, block + "output.dense"), block + "output.LayerNorm")
        vector = x.mean(axis=0)
        return vector / max(np.linalg.norm(vector), 1e-12)

    def encode(self, texts, **kwargs):
        return np.stack([self.embed(text) for text in texts])


class CompactMiniLM(MiniLMService):
    def _load_model(self):
        self.model_source = str(MODEL_DIR / "minilm")
        self.model = Encoder(MODEL_DIR / "minilm")
        samples = [(intent, canonicalize_for_embedding(t))
                   for intent, forms in INTENT_TEMPLATES.items() for t in forms]
        self.template_intents = [k for k, _ in samples]
        self.template_embeddings = self.model.encode([t for _, t in samples])


def load_compact():
    semantic = CompactMiniLM(backend="minilm")
    if semantic.prototype_bank is None:
        raise RuntimeError("Missing prototype bank.")
    return require_trained_hybrid(HybridCommandDetector(semantic=semantic))
