import torch
from sentence_transformers import SentenceTransformer
from safeguard.config import EMBED_MODEL, EMBED_DIM


class TextEncoder:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.model = SentenceTransformer(model_name, device="cpu", local_files_only=True)

    def encode(self, texts: list[str]) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, EMBED_DIM), dtype=torch.float32)

        cleaned = [t if t and t.strip() else "" for t in texts]
        embeddings = self.model.encode(
            cleaned,
            convert_to_tensor=True,
            device="cpu",
            show_progress_bar=False,
        )
        return embeddings.to(dtype=torch.float32)
