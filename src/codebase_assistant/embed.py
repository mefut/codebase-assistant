"""Embed questions and chunks with Qwen3-Embedding-0.6B."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
MAX_LENGTH = 512
BATCH_SIZE = 8
TASK = (
    "Given a question about the FastAPI codebase, "
    "retrieve the code or documentation that answers it"
)


def format_query(question: str) -> str:
    return f"Instruct: {TASK}\nQuery:{question}"


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None) -> None:
        """uploads qwen3-embedding-0.6B to the GPU (or CPU if no GPU) and left-pad the tokenizer"""
        import torch
        from transformers import AutoModel, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        # bcs no word guessing, we don't need AutoModelForCausalLM;
        # AutoModel for getting the last_hidden_state of the last token is enough.
        self.model = (
            AutoModel.from_pretrained(model_name, torch_dtype=torch.float32).to(device).eval()
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed texts in batches of BATCH_SIZE. One (len(texts), 1024) float32 array,
        rows L2-normalized, same order as texts."""
        import numpy as np
        import torch
        import torch.nn.functional as F  # noqa: N812

        if not texts:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)

        # Batch texts of similar length: a batch is padded to its longest text, and in corpus
        # order that padding made the GPU process 2.1-2.3x the real tokens (measured
        # 2026-12-05; length order ~1.01x). Longest first, so an out-of-memory error shows up
        # in the first batch. Results go back to the input order.
        lengths = [
            len(ids)
            for ids in self.tokenizer(texts, truncation=True, max_length=MAX_LENGTH)["input_ids"]
        ]
        order = sorted(range(len(texts)), key=lengths.__getitem__, reverse=True)
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)

        with torch.no_grad():
            for i in range(0, len(texts), BATCH_SIZE):
                idx = order[i : i + BATCH_SIZE]
                batch = [texts[j] for j in idx]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                )

                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                hidden = self.model(**inputs).last_hidden_state

                vecs = F.normalize(hidden[:, -1, :], p=2, dim=1)

                out[idx] = vecs.float().cpu().numpy()

        return out

    def embed_query(self, question: str) -> np.ndarray:
        """One normalized vector for a question"""
        return self.encode([format_query(question)])[0]

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Normalized vectors for chunk texts"""
        return self.encode(texts)

    def close(self) -> None:
        """Free GPU memory so the reranker can load next."""
        import gc

        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
