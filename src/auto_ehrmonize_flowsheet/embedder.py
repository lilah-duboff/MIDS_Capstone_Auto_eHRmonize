import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch

from auto_ehrmonize_flowsheet.config import DEFAULT_MODEL_NAME


class Embedder:
    """
    Accepts a single value or a list of values.
    Returns embedded representation using a sentence transformer.
    """

    def __init__(self, model_name=DEFAULT_MODEL_NAME):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        print(f"Embedder ready on {self.device}")

    @torch.no_grad()
    def _encode(self, texts: list[str], batch_size=64, max_length=32) -> np.ndarray:
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            tok = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)

            out = self.model(**tok).last_hidden_state
            mask = tok["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1).clamp_min(1.0)
            all_embs.append(pooled.cpu().numpy())

        return np.vstack(all_embs).astype(np.float32)

    def embed(self, value) -> np.ndarray:
        if isinstance(value, (list, np.ndarray)):
            texts = [str(v) for v in value]
            return self._encode(texts)
        else:
            texts = [str(value)]
            return self._encode(texts)[0]

    def embed_column(self, series) -> list:
        return [self.embed(val) for val in series]
