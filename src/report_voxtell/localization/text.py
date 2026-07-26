"""Report text encoding for the VoxTell localizer.

The text encoder and the VoxTell backbone are optional, third-party
dependencies; they are imported lazily so the rest of the package stays
installable without them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


class DependencyError(RuntimeError):
    """An optional model dependency is not installed."""


def _require(module_name: str, extra: str) -> Any:
    from importlib import import_module

    try:
        return import_module(module_name)
    except ImportError:
        raise DependencyError(
            f"{module_name} is required for this stage; install the '{extra}' extra "
            "and obtain the third-party weights separately"
        ) from None


def load_backbone(weights_dir: str, device: torch.device) -> torch.nn.Module:
    """Load the official VoxTell network from a local weights directory."""
    predictor_module = _require("voxtell.inference.predictor", "localizer")
    predictor = predictor_module.VoxTellPredictor(str(weights_dir), device=device)
    network = predictor.network
    if not isinstance(network, torch.nn.Module):
        raise DependencyError("VoxTell predictor did not expose a torch module")
    return network


@torch.inference_mode()
def embed_reports(
    texts: Sequence[str],
    *,
    text_model: str,
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 512,
) -> torch.Tensor:
    """Encode reports into the pooled sentence embeddings VoxTell expects."""
    transformers = _require("transformers", "localizer")
    text_embedding = _require("voxtell.utils.text_embedding", "localizer")

    tokenizer = transformers.AutoTokenizer.from_pretrained(text_model, padding_side="left")
    model = transformers.AutoModel.from_pretrained(text_model).eval().to(device)
    try:
        embeddings = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            prompts = text_embedding.wrap_with_instruction(batch)
            tokens = tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            output = model(**tokens)
            pooled = text_embedding.last_token_pool(
                output.last_hidden_state, tokens["attention_mask"]
            )
            embeddings.append(pooled.float().cpu())
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return torch.cat(embeddings)
