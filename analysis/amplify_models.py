from __future__ import annotations

import time
from dataclasses import dataclass
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from types import ModuleType
from types import MethodType
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.run_esmc_end_to_end import token_budget_batches


@dataclass(frozen=True)
class AmplifyModelSpec:
    key: str
    model_id: str
    display_name: str
    revision: str
    embedding_dimension: int = 640


MODEL_SPECS = {
    "amplify_120m": AmplifyModelSpec(
        key="amplify_120m",
        model_id="chandar-lab/AMPLIFY_120M",
        display_name="AMPLIFY-120M",
        revision="d918a9e8c64dc43f6ec4996022c3deba14d66470",
    ),
    "sa_amplify_120m": AmplifyModelSpec(
        key="sa_amplify_120m",
        model_id="chandar-lab/SaAMPLIFY_120M",
        display_name="SaAMPLIFY-120M",
        revision="4b3eae68e31178079b9a7df7ab6ddb5eedcad939",
    ),
}


class SwiGLU(nn.Module):
    """Portable equivalent of xFormers' packed SwiGLU module."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int | None = None,
        bias: bool = True,
        **_: object,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        self.w12 = nn.Linear(
            in_features,
            2 * hidden_features,
            bias=bias,
        )
        self.w3 = nn.Linear(
            hidden_features,
            out_features,
            bias=bias,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        gate, value = self.w12(inputs).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * value)


def install_non_cuda_xformers_compat(device: torch.device) -> bool:
    """Provide the two imported xFormers symbols on platforms without xFormers."""
    if device.type == "cuda" or find_spec("xformers") is not None:
        return False

    def unavailable_attention(*_: object, **__: object) -> torch.Tensor:
        raise RuntimeError(
            "xFormers attention is unavailable; use a non-CUDA device so "
            "AMPLIFY dispatches to PyTorch scaled_dot_product_attention"
        )

    package = ModuleType("xformers")
    package.__spec__ = ModuleSpec("xformers", loader=None, is_package=True)
    package.__path__ = []
    ops = ModuleType("xformers.ops")
    ops.__spec__ = ModuleSpec("xformers.ops", loader=None)
    ops.SwiGLU = SwiGLU
    ops.memory_efficient_attention = unavailable_attention
    package.ops = ops
    sys.modules["xformers"] = package
    sys.modules["xformers.ops"] = ops
    return True


def _portable_attention_block(
    block,
    inputs: torch.Tensor,
    attention_mask: torch.Tensor | None,
    freqs_cis: torch.Tensor,
    output_attentions: bool,
):
    """AMPLIFY attention with reshape support for non-contiguous MPS outputs."""
    batch_size, seq_len, _ = inputs.shape
    query = block.q(inputs)
    key = block.k(inputs)
    value = block.v(inputs)
    query = query.view(
        batch_size,
        seq_len,
        block.config.num_attention_heads,
        block.d_head,
    )
    key = key.view(
        batch_size,
        seq_len,
        block.config.num_attention_heads,
        block.d_head,
    )
    value = value.view(
        batch_size,
        seq_len,
        block.config.num_attention_heads,
        block.d_head,
    )
    rotary = block.__dict__["_amplify_apply_rotary_emb"]
    query, key = rotary(query, key, freqs_cis)

    attention_weights = None
    if output_attentions:
        attention_weights = (
            query.permute(0, 2, 1, 3)
            @ key.permute(0, 2, 3, 1)
            / (query.size(-1) ** 0.5)
        )
        if attention_mask is not None:
            attention_weights = attention_weights + attention_mask
        attention_weights = attention_weights.softmax(-1)

    attention = F.scaled_dot_product_attention(
        query=query.transpose(1, 2),
        key=key.transpose(1, 2),
        value=value.transpose(1, 2),
        attn_mask=attention_mask,
        dropout_p=block.config.dropout_prob if block.training else 0,
    ).transpose(1, 2)
    attention = attention.reshape(
        batch_size,
        seq_len,
        block.config.num_attention_heads * block.d_head,
    )
    scores = block.wo(attention)
    return block.resid_dropout(scores), attention_weights


def configure_for_embedding(model, device: torch.device) -> bool:
    """Expose the final normalized representation without the unused LM head."""
    decoder = getattr(model, "decoder", None)
    if not isinstance(decoder, nn.Linear):
        raise TypeError("Expected AMPLIFY decoder to be a linear layer")
    model.decoder = nn.Identity()
    patched_attention = False
    if device.type != "cuda":
        blocks = getattr(model, "transformer_encoder", None)
        if blocks is None:
            raise TypeError("Expected AMPLIFY transformer_encoder blocks")
        for block in blocks:
            block.__dict__["_amplify_apply_rotary_emb"] = (
                block._att_block.__func__.__globals__["apply_rotary_emb"]
            )
            block._att_block = MethodType(_portable_attention_block, block)
        patched_attention = True
    return patched_attention


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def torch_dtype(name: str) -> torch.dtype:
    choices = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    try:
        return choices[name]
    except KeyError as error:
        raise ValueError(
            f"Unknown dtype {name!r}; expected one of {sorted(choices)}"
        ) from error


def residue_mean_pool(
    hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    special_tokens_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean-pool amino-acid tokens while excluding padding and specials."""
    if hidden_state.ndim != 3:
        raise ValueError("hidden_state must have shape [batch, tokens, channels]")
    expected = hidden_state.shape[:2]
    if attention_mask.shape != expected or special_tokens_mask.shape != expected:
        raise ValueError("Token masks must match the first two hidden dimensions")
    residue_mask = attention_mask.bool() & ~special_tokens_mask.bool()
    residue_count = residue_mask.sum(dim=1)
    if (residue_count == 0).any():
        raise ValueError("Every sequence must contain at least one residue token")
    weighted = hidden_state * residue_mask.unsqueeze(-1)
    return weighted.sum(dim=1) / residue_count.unsqueeze(-1)


def fixed_gaussian_projection(
    input_dimension: int,
    output_dimension: int,
    seed: int,
) -> np.ndarray:
    """Create a data-independent Gaussian projection for residue embeddings."""
    if input_dimension < 1 or output_dimension < 1:
        raise ValueError("Projection dimensions must be positive")
    rng = np.random.default_rng(seed)
    projection = rng.normal(
        loc=0.0,
        scale=1.0 / np.sqrt(output_dimension),
        size=(input_dimension, output_dimension),
    )
    return projection.astype(np.float32)


def projected_residue_summary(
    projected_residues: np.ndarray,
) -> np.ndarray:
    """Summarize one sequence without discarding its cached residue vectors.

    The returned vector contains the projected residue mean, standard
    deviation, and mean representations of the N-terminal, middle, and
    C-terminal thirds.
    """
    projected_residues = np.asarray(projected_residues, dtype=np.float32)
    if projected_residues.ndim != 2 or len(projected_residues) == 0:
        raise ValueError(
            "projected_residues must have shape [positive_length, channels]"
        )
    segments = np.array_split(projected_residues, 3, axis=0)
    segment_means = [
        (
            segment.mean(axis=0, dtype=np.float64)
            if len(segment)
            else projected_residues.mean(axis=0, dtype=np.float64)
        )
        for segment in segments
    ]
    return np.concatenate(
        [
            projected_residues.mean(axis=0, dtype=np.float64),
            projected_residues.std(axis=0, dtype=np.float64),
            *segment_means,
        ]
    ).astype(np.float32)


def sequence_chunk_windows(
    sequence: str,
    chunk_size: int,
    max_chunks: int | None = None,
) -> list[str]:
    """Split a sequence fully or sample evenly spaced fixed-size windows."""
    if not sequence or chunk_size < 1:
        raise ValueError("sequence and chunk_size must be positive")
    if max_chunks is not None and max_chunks < 1:
        raise ValueError("max_chunks must be positive")
    starts = list(range(0, len(sequence), chunk_size))
    if max_chunks is not None and len(starts) > max_chunks:
        if max_chunks == 1:
            starts = [max((len(sequence) - chunk_size) // 2, 0)]
        else:
            last_start = max(len(sequence) - chunk_size, 0)
            starts = np.rint(
                np.linspace(0, last_start, num=max_chunks)
            ).astype(int).tolist()
    return [sequence[start : start + chunk_size] for start in starts]


def embed_family_projected_residues(
    model,
    tokenizer,
    sequences: list[str],
    projection: np.ndarray,
    device: torch.device,
    token_budget: int,
    max_batch_size: int,
    expected_dimension: int = 640,
) -> tuple[dict[str, np.ndarray], dict[str, float | int]]:
    """Cache projected last-layer vectors for every amino-acid residue."""
    if not sequences:
        raise ValueError("A family must contain at least one sequence")
    projection = np.asarray(projection, dtype=np.float32)
    if projection.ndim != 2 or projection.shape[0] != expected_dimension:
        raise ValueError(
            "Projection must have shape "
            f"[{expected_dimension}, projected_dimension]"
        )
    batches = token_budget_batches(
        sequences,
        token_budget=token_budget,
        max_batch_size=max_batch_size,
    )
    projected_dimension = projection.shape[1]
    projected_by_sequence: list[np.ndarray | None] = [None] * len(sequences)
    summaries = np.empty(
        (len(sequences), 5 * projected_dimension),
        dtype=np.float32,
    )
    lengths = np.asarray(list(map(len, sequences)), dtype=np.int64)
    projection_tensor = torch.from_numpy(projection).to(
        device=device,
        dtype=next(model.parameters()).dtype,
    )
    padded_tokens = 0
    residue_tokens = 0
    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for indices in batches:
            batch_sequences = [sequences[index] for index in indices]
            encoded = tokenizer(
                batch_sequences,
                add_special_tokens=True,
                padding=True,
                return_attention_mask=True,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            special_tokens_mask = encoded.pop("special_tokens_mask")
            encoded.pop("token_type_ids", None)
            encoded = {
                name: tensor.to(device)
                for name, tensor in encoded.items()
            }
            attention_mask = encoded["attention_mask"]
            special_tokens_mask = special_tokens_mask.to(device)
            residue_mask = attention_mask.bool() & ~special_tokens_mask.bool()
            padded_tokens += int(encoded["input_ids"].numel())
            residue_tokens += sum(map(len, batch_sequences))
            encoded["attention_mask"] = torch.where(
                attention_mask.bool(),
                torch.zeros(
                    (),
                    dtype=next(model.parameters()).dtype,
                    device=device,
                ),
                torch.full(
                    (),
                    float("-inf"),
                    dtype=next(model.parameters()).dtype,
                    device=device,
                ),
            )
            output = model(**encoded)
            hidden = _embedding_hidden_state(output)
            if hidden.shape[-1] != expected_dimension:
                raise ValueError(
                    f"Expected hidden size {expected_dimension}, "
                    f"got {hidden.shape[-1]}"
                )
            for local_position, global_index in enumerate(indices):
                residues = hidden[local_position, residue_mask[local_position]]
                projected = (
                    residues @ projection_tensor
                ).float().cpu().numpy()
                expected_length = len(batch_sequences[local_position])
                if projected.shape != (
                    expected_length,
                    projected_dimension,
                ):
                    raise AssertionError(
                        "Residue token count does not match raw sequence length"
                    )
                projected_by_sequence[global_index] = projected.astype(
                    np.float16,
                )
                summaries[global_index] = projected_residue_summary(projected)
            del output, hidden, encoded
    synchronize(device)
    if any(value is None for value in projected_by_sequence):
        raise RuntimeError("Not every sequence received projected residues")
    offsets = np.concatenate(
        [np.zeros(1, dtype=np.int64), np.cumsum(lengths, dtype=np.int64)]
    )
    flattened = np.concatenate(projected_by_sequence, axis=0)
    if flattened.shape != (int(lengths.sum()), projected_dimension):
        raise AssertionError("Flattened residue cache has an invalid shape")
    return {
        "projected_residues": flattened,
        "offsets": offsets,
        "summaries": summaries,
        "lengths": lengths,
    }, {
        "embedding_seconds": time.perf_counter() - started,
        "n_batches": len(batches),
        "padded_tokens": padded_tokens,
        "residue_tokens": residue_tokens,
        "projection_dimension": projected_dimension,
    }


def embed_family_pooled_and_projected_summaries(
    model,
    tokenizer,
    sequences: list[str],
    projection: np.ndarray,
    device: torch.device,
    token_budget: int,
    max_batch_size: int,
    expected_dimension: int = 640,
    max_residues_per_chunk: int | None = None,
    max_chunks_per_sequence: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float | int]]:
    """Compute pooled embeddings and residue summaries in one model pass.

    Unlike ``embed_family_projected_residues``, this inference-oriented
    variant does not retain every projected residue vector. It is therefore
    suitable for large external corpora when only the adaptive model's static
    residue summaries are needed.
    """
    if not sequences:
        raise ValueError("A family must contain at least one sequence")
    projection = np.asarray(projection, dtype=np.float32)
    if projection.ndim != 2 or projection.shape[0] != expected_dimension:
        raise ValueError(
            "Projection must have shape "
            f"[{expected_dimension}, projected_dimension]"
        )
    if max_residues_per_chunk is not None and max_residues_per_chunk < 1:
        raise ValueError("max_residues_per_chunk must be positive")
    if max_chunks_per_sequence is not None and max_chunks_per_sequence < 1:
        raise ValueError("max_chunks_per_sequence must be positive")
    chunk_sequences: list[str] = []
    chunk_parents: list[int] = []
    embedded_lengths = np.zeros(len(sequences), dtype=np.int64)
    for parent, sequence in enumerate(sequences):
        chunk_size = max_residues_per_chunk or len(sequence)
        for chunk in sequence_chunk_windows(
            sequence,
            chunk_size,
            max_chunks_per_sequence,
        ):
            chunk_sequences.append(chunk)
            chunk_parents.append(parent)
            embedded_lengths[parent] += len(chunk)
    batches = token_budget_batches(
        chunk_sequences,
        token_budget=token_budget,
        max_batch_size=max_batch_size,
    )
    projected_dimension = projection.shape[1]
    embedding_sums = np.zeros(
        (len(sequences), expected_dimension),
        dtype=np.float64,
    )
    projected_by_sequence: list[list[np.ndarray]] = [
        [] for _ in sequences
    ]
    lengths = np.asarray(list(map(len, sequences)), dtype=np.int64)
    projection_tensor = torch.from_numpy(projection).to(
        device=device,
        dtype=next(model.parameters()).dtype,
    )
    padded_tokens = 0
    residue_tokens = 0
    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for indices in batches:
            batch_sequences = [chunk_sequences[index] for index in indices]
            encoded = tokenizer(
                batch_sequences,
                add_special_tokens=True,
                padding=True,
                return_attention_mask=True,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            special_tokens_mask = encoded.pop("special_tokens_mask")
            encoded.pop("token_type_ids", None)
            encoded = {
                name: tensor.to(device)
                for name, tensor in encoded.items()
            }
            attention_mask = encoded["attention_mask"]
            special_tokens_mask = special_tokens_mask.to(device)
            residue_mask = attention_mask.bool() & ~special_tokens_mask.bool()
            padded_tokens += int(encoded["input_ids"].numel())
            residue_tokens += sum(map(len, batch_sequences))
            encoded["attention_mask"] = torch.where(
                attention_mask.bool(),
                torch.zeros(
                    (),
                    dtype=next(model.parameters()).dtype,
                    device=device,
                ),
                torch.full(
                    (),
                    float("-inf"),
                    dtype=next(model.parameters()).dtype,
                    device=device,
                ),
            )
            output = model(**encoded)
            hidden = _embedding_hidden_state(output)
            if hidden.shape[-1] != expected_dimension:
                raise ValueError(
                    f"Expected hidden size {expected_dimension}, "
                    f"got {hidden.shape[-1]}"
                )
            for local_position, chunk_index in enumerate(indices):
                residues = hidden[local_position, residue_mask[local_position]]
                expected_length = len(batch_sequences[local_position])
                if residues.shape != (expected_length, expected_dimension):
                    raise AssertionError(
                        "Residue token count does not match raw sequence length"
                    )
                parent = chunk_parents[chunk_index]
                embedding_sums[parent] += (
                    residues.float().sum(dim=0).cpu().numpy()
                )
                projected = (
                    residues @ projection_tensor
                ).float().cpu().numpy()
                projected_by_sequence[parent].append(projected)
            del output, hidden, encoded
    synchronize(device)
    offsets = np.concatenate(
        [np.zeros(1, dtype=np.int64), np.cumsum(lengths, dtype=np.int64)]
    )
    embeddings = (embedding_sums / embedded_lengths[:, None]).astype(np.float32)
    summaries = np.vstack(
        [
            projected_residue_summary(np.concatenate(parts, axis=0))
            for parts in projected_by_sequence
        ]
    )
    return {
        "embeddings": embeddings,
        "summaries": summaries,
        "offsets": offsets,
        "lengths": lengths,
        "embedded_lengths": embedded_lengths,
    }, {
        "embedding_seconds": time.perf_counter() - started,
        "n_batches": len(batches),
        "padded_tokens": padded_tokens,
        "residue_tokens": residue_tokens,
        "projection_dimension": projected_dimension,
        "input_sequences": len(sequences),
        "model_chunks": len(chunk_sequences),
        "max_residues_per_chunk": max_residues_per_chunk,
        "max_chunks_per_sequence": max_chunks_per_sequence,
    }


def _embedding_hidden_state(output) -> torch.Tensor:
    hidden = getattr(output, "last_hidden_state", None)
    if hidden is None:
        logits = getattr(output, "logits", None)
        if isinstance(logits, torch.Tensor) and logits.ndim == 3:
            hidden = logits
    if hidden is None and isinstance(output, (tuple, list)) and output:
        hidden = output[0]
    if hidden is None:
        raise TypeError("Model output does not contain an embedding hidden state")
    return hidden


def embed_family(
    model,
    tokenizer,
    sequences: list[str],
    device: torch.device,
    token_budget: int,
    max_batch_size: int,
    expected_dimension: int = 640,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Compute last-layer, residue-only mean embeddings for one family."""
    if not sequences:
        raise ValueError("A family must contain at least one sequence")
    batches = token_budget_batches(
        sequences,
        token_budget=token_budget,
        max_batch_size=max_batch_size,
    )
    embeddings = np.empty(
        (len(sequences), expected_dimension),
        dtype=np.float32,
    )
    padded_tokens = 0
    residue_tokens = 0
    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for indices in batches:
            batch_sequences = [sequences[index] for index in indices]
            encoded = tokenizer(
                batch_sequences,
                add_special_tokens=True,
                padding=True,
                return_attention_mask=True,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            special_tokens_mask = encoded.pop("special_tokens_mask")
            encoded.pop("token_type_ids", None)
            encoded = {
                name: tensor.to(device)
                for name, tensor in encoded.items()
            }
            attention_mask = encoded["attention_mask"]
            special_tokens_mask = special_tokens_mask.to(device)
            padded_tokens += int(encoded["input_ids"].numel())
            residue_tokens += sum(map(len, batch_sequences))
            encoded["attention_mask"] = torch.where(
                attention_mask.bool(),
                torch.zeros((), dtype=next(model.parameters()).dtype, device=device),
                torch.full(
                    (),
                    float("-inf"),
                    dtype=next(model.parameters()).dtype,
                    device=device,
                ),
            )
            output = model(**encoded)
            hidden = _embedding_hidden_state(output)
            if hidden.shape[-1] != expected_dimension:
                raise ValueError(
                    f"Expected hidden size {expected_dimension}, "
                    f"got {hidden.shape[-1]}"
                )
            pooled = residue_mean_pool(
                hidden,
                attention_mask,
                special_tokens_mask,
            )
            pooled_cpu = pooled.float().cpu().numpy()
            embeddings[indices] = pooled_cpu
            del output, hidden, pooled, pooled_cpu, encoded
    synchronize(device)
    return embeddings, {
        "embedding_seconds": time.perf_counter() - started,
        "n_batches": len(batches),
        "padded_tokens": padded_tokens,
        "residue_tokens": residue_tokens,
    }


def embed_family_layers(
    model,
    tokenizer,
    sequences: list[str],
    device: torch.device,
    token_budget: int,
    max_batch_size: int,
    layer_numbers: tuple[int, ...],
    expected_dimension: int = 640,
    normalize_intermediate: bool = False,
) -> tuple[dict[int, np.ndarray], dict[str, float | int]]:
    """Mean-pool several AMPLIFY layers in one model pass.

    Layer numbers are one-based transformer block numbers. By default,
    intermediate layers use the raw states exposed by AMPLIFY's
    ``hidden_states`` convention. The final layer is normalized exactly as
    in ``embed_family``. ``normalize_intermediate=True`` is an explicit
    sensitivity analysis that applies the trained final normalization to
    every selected layer.
    """
    if not sequences:
        raise ValueError("A family must contain at least one sequence")
    blocks = getattr(model, "transformer_encoder", None)
    if blocks is None:
        raise TypeError("Expected AMPLIFY transformer_encoder blocks")
    layer_numbers = tuple(dict.fromkeys(int(value) for value in layer_numbers))
    if not layer_numbers:
        raise ValueError("At least one layer number is required")
    if min(layer_numbers) < 1 or max(layer_numbers) > len(blocks):
        raise ValueError(
            f"Layer numbers must lie between 1 and {len(blocks)}"
        )
    final_norm = getattr(model, "layer_norm_2", nn.Identity())
    batches = token_budget_batches(
        sequences,
        token_budget=token_budget,
        max_batch_size=max_batch_size,
    )
    embeddings = {
        layer_number: np.empty(
            (len(sequences), expected_dimension),
            dtype=np.float32,
        )
        for layer_number in layer_numbers
    }
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for layer_number in layer_numbers:
        def capture_output(
            _module,
            _inputs,
            output,
            selected_layer: int = layer_number,
        ) -> None:
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            captured[selected_layer] = hidden

        hooks.append(
            blocks[layer_number - 1].register_forward_hook(capture_output)
        )

    padded_tokens = 0
    residue_tokens = 0
    synchronize(device)
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            for indices in batches:
                captured.clear()
                batch_sequences = [sequences[index] for index in indices]
                encoded = tokenizer(
                    batch_sequences,
                    add_special_tokens=True,
                    padding=True,
                    return_attention_mask=True,
                    return_special_tokens_mask=True,
                    return_tensors="pt",
                )
                special_tokens_mask = encoded.pop("special_tokens_mask")
                encoded.pop("token_type_ids", None)
                encoded = {
                    name: tensor.to(device)
                    for name, tensor in encoded.items()
                }
                attention_mask = encoded["attention_mask"]
                special_tokens_mask = special_tokens_mask.to(device)
                padded_tokens += int(encoded["input_ids"].numel())
                residue_tokens += sum(map(len, batch_sequences))
                encoded["attention_mask"] = torch.where(
                    attention_mask.bool(),
                    torch.zeros(
                        (),
                        dtype=next(model.parameters()).dtype,
                        device=device,
                    ),
                    torch.full(
                        (),
                        float("-inf"),
                        dtype=next(model.parameters()).dtype,
                        device=device,
                    ),
                )
                output = model(**encoded)
                if set(captured) != set(layer_numbers):
                    raise RuntimeError(
                        "Not every requested AMPLIFY layer was captured"
                )
                for layer_number in layer_numbers:
                    hidden = captured[layer_number]
                    if (
                        normalize_intermediate
                        or layer_number == len(blocks)
                    ):
                        hidden = final_norm(hidden)
                    if hidden.shape[-1] != expected_dimension:
                        raise ValueError(
                            f"Expected hidden size {expected_dimension}, "
                            f"got {hidden.shape[-1]}"
                        )
                    pooled = residue_mean_pool(
                        hidden,
                        attention_mask,
                        special_tokens_mask,
                    )
                    embeddings[layer_number][indices] = (
                        pooled.float().cpu().numpy()
                    )
                del output, encoded
                captured.clear()
    finally:
        for hook in hooks:
            hook.remove()
    synchronize(device)
    return embeddings, {
        "embedding_seconds": time.perf_counter() - started,
        "n_batches": len(batches),
        "padded_tokens": padded_tokens,
        "residue_tokens": residue_tokens,
        "n_selected_layers": len(layer_numbers),
        "normalized_intermediate_layers": normalize_intermediate,
    }
