"""Rerank retrieved snippets by relevance to the question"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from codebase_assistant.search import Snippet

MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
MAX_LENGTH = 512
BATCH_SIZE = 8

INSTRUCTION = (
    "Given a question about the FastAPI codebase, judge whether this code or "
    "documentation snippet contains information that helps answer it"
)
# Exact strings from the model card. Don't change them: the model was trained on this format.
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    'the Query and the Instruct provided. Note that the answer can only be "yes" or '
    '"no".<|im_end|>\n<|im_start|>user\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def format_document(s: Snippet) -> str:
    """The text the reranker scores. Today: 'path:start-end' then the lines."""
    loc = f"{s.path}:{s.start_line}-{s.end_line}"
    if s.label:
        # chunk_label returns "path | detail"; strip the repeated path if present
        detail = s.label.removeprefix(f"{s.path} | ").removeprefix(s.path)
        header = f"{loc} | {detail}" if detail else loc
    else:
        header = loc
    return f"{header}\n{s.text}"


def format_pair(query: str, document: str) -> str:
    return f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {document}"


class Reranker:
    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = (
            AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device).eval()
        )

        self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_id = self.tokenizer.convert_tokens_to_ids("no")

        self.prefix_ids = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(SUFFIX, add_special_tokens=False)

    def score(self, query: str, documents: list[str]) -> list[float]:
        """One relevance score in 0..1 per document, same order as `documents`."""
        import torch

        if not documents:
            return []

        max_body = MAX_LENGTH - len(self.prefix_ids) - len(self.suffix_ids)
        all_scores: list[float] = []

        with torch.no_grad():
            for i in range(0, len(documents), BATCH_SIZE):
                batch = documents[i : i + BATCH_SIZE]
                pairs = [format_pair(query, d) for d in batch]

                encoded = self.tokenizer(
                    pairs,
                    padding=False,
                    truncation=True,
                    max_length=max_body,
                    add_special_tokens=False,
                )
                wrapped = [self.prefix_ids + row + self.suffix_ids for row in encoded["input_ids"]]

                inputs = self.tokenizer.pad(
                    {"input_ids": wrapped}, padding=True, return_tensors="pt"
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, :]
                pair_logits = logits[:, [self.no_id, self.yes_id]]
                probs = torch.softmax(pair_logits.float(), dim=-1)[:, 1]
                all_scores.extend(probs.cpu().tolist())

        return all_scores

    def rerank(self, query: str, snippets: list[Snippet], top_k: int = 8) -> list[Snippet]:
        """The top_k snippets, most relevant first."""
        if not snippets:
            return []

        docs = [format_document(s) for s in snippets]
        scores = self.score(query, docs)

        ranked = sorted(zip(scores, snippets, strict=True), key=lambda item: item[0], reverse=True)
        return [s for _, s in ranked[:top_k]]
