from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

import firefly as ff
from examples._shared import (
    emit_result,
    parse_arguments,
    save_and_verify,
)

type IntArray = npt.NDArray[np.int64]
type KVCache = tuple[ff.Tensor, ff.Tensor]

_SEED = 2103
_CORPUS_PATH = Path(__file__).parent / "data" / "tiny_corpus.txt"


class MiniGPT(ff.nn.Module):
    context_length: int
    token_embedding: ff.nn.Embedding
    position_embedding: ff.Parameter
    attention: ff.nn.MultiheadAttention
    first_norm: ff.nn.RMSNorm
    first_feedforward: ff.nn.Linear
    second_feedforward: ff.nn.Linear
    second_norm: ff.nn.RMSNorm

    def __init__(
        self,
        vocabulary_size: int,
        context_length: int,
        width: int,
        heads: int,
    ) -> None:
        super().__init__()
        self.context_length = context_length
        self.token_embedding = ff.nn.Embedding(vocabulary_size, width)
        self.position_embedding = ff.Parameter(
            ff.nn.init.normal(
                (context_length, width),
                mean=0.0,
                std=0.02,
            )
        )
        self.attention = ff.nn.MultiheadAttention(
            width,
            heads,
            dropout=0.0,
            batch_first=True,
        )
        self.first_norm = ff.nn.RMSNorm(width)
        self.first_feedforward = ff.nn.Linear(width, 2 * width)
        self.second_feedforward = ff.nn.Linear(2 * width, width)
        self.second_norm = ff.nn.RMSNorm(width)

    def forward(self, tokens: ff.Tensor | npt.ArrayLike) -> dict[str, ff.Tensor]:
        hidden = self.token_embedding(tokens)
        hidden = hidden + self.position_embedding[: hidden.shape[1]]
        attended, _ = cast(
            tuple[ff.Tensor, ff.Tensor | None],
            self.attention(
                hidden,
                hidden,
                hidden,
                need_weights=False,
                is_causal=True,
            ),
        )
        return {"logits": self._logits(hidden, attended)}

    def decode(
        self, tokens: IntArray, cache: KVCache | None = None
    ) -> tuple[ff.Tensor, KVCache]:
        offset = 0 if cache is None else cache[0].shape[2]
        end = offset + tokens.shape[1]
        if end > self.context_length:
            raise ValueError("Tokens and cache exceed the context length")
        hidden = self.token_embedding(tokens) + self.position_embedding[offset:end]
        layer = self.attention
        assert layer.in_proj_weight is not None
        qkv = ff.linear(hidden, layer.in_proj_weight, layer.in_proj_bias)
        query, key, value = ff.chunk(qkv, 3, axis=-1)
        attended, keys, values = ff.attention(
            query,
            key,
            value,
            q_num_heads=layer.num_heads,
            kv_num_heads=layer.num_heads,
            is_causal=True,
            past_key=None if cache is None else cache[0],
            past_value=None if cache is None else cache[1],
            return_cache=True,
        )
        return self._logits(hidden, layer.out_proj(attended)), (keys, values)

    def _logits(self, hidden: ff.Tensor, attended: ff.Tensor) -> ff.Tensor:
        hidden = cast(ff.Tensor, self.first_norm(hidden + attended))
        feedforward = self.second_feedforward(ff.gelu(self.first_feedforward(hidden)))
        hidden = cast(ff.Tensor, self.second_norm(hidden + feedforward))
        return ff.linear(hidden, self.token_embedding.weight)


def training_windows(
    text: str,
    context_length: int,
    count: int,
) -> tuple[IntArray, IntArray, tuple[str, ...]]:
    vocabulary = tuple(sorted(set(text)))
    indices = {character: index for index, character in enumerate(vocabulary)}
    encoded = np.asarray([indices[character] for character in text], dtype=np.int64)
    if len(encoded) <= context_length:
        raise ValueError("the corpus must be longer than the context length")
    window_count = min(count, len(encoded) - context_length)
    inputs = np.stack(
        tuple(encoded[start : start + context_length] for start in range(window_count))
    )
    targets = np.stack(
        tuple(
            encoded[start + 1 : start + context_length + 1]
            for start in range(window_count)
        )
    )
    return inputs, targets, vocabulary


def _loss(
    model: ff.nn.Module,
    tokens: IntArray,
    targets: IntArray,
) -> ff.Tensor:
    outputs = cast(dict[str, ff.Tensor], model(tokens))
    class_first = ff.transpose(outputs["logits"], (0, 2, 1))
    return ff.cross_entropy(class_first, targets)


def sample(
    model: MiniGPT,
    seed_tokens: IntArray,
    vocabulary: tuple[str, ...],
    token_count: int,
) -> str:
    generated = seed_tokens[0].tolist()
    cache: KVCache | None = None
    tokens = seed_tokens
    for _ in range(token_count):
        logits, (keys, values) = model.decode(tokens, cache)
        _, indices = ff.topk(logits[:, -1, :], 1)
        # Materialize the cache so the next step does not replay the prefix.
        token, k, v = ff.eval(indices, keys, values)
        generated.append(int(token.item()))
        if k.shape[2] == model.context_length:
            # Sliding the window changes every learned position embedding.
            tokens = np.asarray([generated[-model.context_length :]], dtype=np.int64)
            cache = None
        else:
            tokens = np.asarray(token, dtype=np.int64)
            cache = ff.Tensor(k), ff.Tensor(v)
    return "".join(vocabulary[index] for index in generated)


def run(smoke: bool, output: Path, device: str = "numpy") -> dict[str, object]:
    ff.manual_seed(_SEED)
    context_length = 4 if smoke else 8
    width = 4 if smoke else 8
    heads = 1 if smoke else 2
    steps = 4 if smoke else 20
    text = _CORPUS_PATH.read_text(encoding="utf-8")
    tokens, targets, vocabulary = training_windows(
        text,
        context_length,
        4 if smoke else 16,
    )
    with ff.default_device(device):
        model = MiniGPT(
            len(vocabulary),
            context_length,
            width,
            heads,
        )
        optimizer = ff.optim.AdamW(
            model.parameters(),
            lr=0.02,
            weight_decay=0.0,
        )
        schedule = ff.optim.schedules.linear_warmup_cosine(
            0.02,
            warmup_steps=1,
            total_steps=steps + 1,
            min_lr=0.002,
        )
        initial_loss = _loss(model, tokens, targets).item()
        for step in range(steps):
            optimizer.lr = schedule(step + 1)
            loss = _loss(model, tokens, targets)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        final_loss = _loss(model, tokens, targets).item()
        if final_loss >= initial_loss:
            raise AssertionError("mini-GPT training did not reduce the loss")

        model.eval()
        generated = sample(
            model,
            tokens[:1, : context_length // 2],
            vocabulary,
            token_count=4 if smoke else 12,
        )
        maximum_error = save_and_verify(
            model,
            output,
            {"tokens": tokens[:1]},
            static=True,
        )
    return {
        "bundle_max_abs_error": maximum_error,
        "context_length": context_length,
        "final_loss": final_loss,
        "initial_loss": initial_loss,
        "sample": generated,
        "steps": steps,
    }


def main() -> None:
    arguments = parse_arguments("mini_gpt")
    emit_result(run(arguments.smoke, arguments.output, arguments.device))


if __name__ == "__main__":
    main()
