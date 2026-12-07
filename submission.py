"""TIGER: residual-quantized semantic IDs and autoregressive retrieval."""
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
import random
import sys
from typing import Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F

Code = tuple[int, ...]


def residual_quantize(x: Tensor, codebooks: Tensor) -> tuple[Tensor, Tensor]:
    residual = x
    quantized = torch.zeros_like(x)
    indices = []
    for book in codebooks:
        distance = (residual[:, None] - book[None]).square().sum(-1)
        index = distance.argmin(-1)
        selected = book[index]
        indices.append(index)
        quantized = quantized + selected
        residual = residual - selected
    return torch.stack(indices, dim=1), quantized


def make_semantic_ids(item_codes: dict[int, Code]) -> dict[int, Code]:
    groups = defaultdict(list)
    for item, code in item_codes.items():
        groups[tuple(code)].append(item)
    result = {}
    for code, items in groups.items():
        for suffix, item in enumerate(sorted(items)):
            result[item] = code + (suffix,)
    return result


def _catalog_tree(valid_ids):
    children = defaultdict(set)
    for code in valid_ids:
        for depth, token in enumerate(code):
            children[code[:depth]].add(token)
    return {prefix: sorted(tokens) for prefix, tokens in children.items()}


def _search(step, children, length, beam_size, k, trace=None):
    if beam_size <= 0 or k <= 0:
        return []
    beam = [((), 0.0)]
    for depth in range(length):
        prefixes = [prefix for prefix, _ in beam]
        if hasattr(step, 'batch'):
            logits = step.batch(prefixes)
        else:
            logits = torch.stack([step(prefix) for prefix in prefixes])
        log_probs = F.log_softmax(logits, dim=-1).tolist()
        candidates = []
        for (prefix, score), row in zip(beam, log_probs):
            candidates.extend((prefix + (token,), score + row[token])
                              for token in children.get(prefix, []))
        beam = sorted(candidates, key=lambda pair: (-pair[1], pair[0]))[:beam_size]
        if trace is not None:
            trace.append([(prefix, score) for prefix, score in beam])
        if not beam:
            break
    return [prefix for prefix, _ in beam[:k] if len(prefix) == length]


def beam_search(step: Callable[[Code], Tensor], valid_ids: list[Code],
                beam_size: int, k: int) -> list[Code]:
    if not valid_ids:
        return []
    return _search(step, _catalog_tree(valid_ids), len(valid_ids[0]), beam_size, k)


class RQVAE(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int, levels: int, entries: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(feature_dim, 64), nn.ReLU(),
                                     nn.Linear(64, latent_dim))
        self.codebooks = nn.Parameter(torch.randn(levels, entries, latent_dim) * .02)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 64), nn.ReLU(),
                                     nn.Linear(64, feature_dim))

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        latent = self.encoder(features)
        codes, quantized = residual_quantize(latent, self.codebooks)
        residual = latent
        loss = latent.new_zeros(())
        for level, book in enumerate(self.codebooks):
            selected = book[codes[:, level]]
            loss = loss + F.mse_loss(selected, residual.detach())
            loss = loss + .25 * F.mse_loss(residual, selected.detach())
            residual = residual - selected.detach()
        straight_through = latent + (quantized - latent).detach()
        return self.decoder(straight_through), codes, loss

    @torch.no_grad()
    def initialize_codebooks(self, features):
        residual = self.encoder(features)
        for book in self.codebooks:
            centers = residual[torch.randperm(len(residual))[:len(book)]]
            for _ in range(20):
                distances = (residual[:, None] - centers[None]).square().sum(-1)
                labels = distances.argmin(-1)
                updated = []
                for index in range(len(book)):
                    assigned = residual[labels == index]
                    updated.append(assigned.mean(0) if len(assigned) else centers[index])
                centers = torch.stack(updated)
            book.copy_(centers)
            residual = residual - centers[labels]


class Seq2Seq(nn.Module):
    def __init__(self, vocab_size: int, hidden: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.positions = nn.Embedding(2048, hidden)
        layer = nn.TransformerEncoderLayer(hidden, 4, hidden * 2, .1,
                    activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(hidden),
                                             enable_nested_tensor=False)
        layer = nn.TransformerDecoderLayer(hidden, 4, hidden * 2, .1,
                    activation='gelu', batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 2, norm=nn.LayerNorm(hidden))
        self.output = nn.Linear(hidden, vocab_size)

    def embed(self, tokens):
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        return self.embedding(tokens) + self.positions(positions)

    def encode(self, source):
        pad = source.eq(0)
        return self.encoder(self.embed(source), src_key_padding_mask=pad), pad

    def decode(self, memory, pad, decoder_input):
        length = decoder_input.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=decoder_input.device).triu(1)
        hidden = self.decoder(self.embed(decoder_input), memory, tgt_mask=causal,
                              memory_key_padding_mask=pad)
        return self.output(hidden)

    def forward(self, source: Tensor, decoder_input: Tensor) -> Tensor:
        memory, pad = self.encode(source)
        return self.decode(memory, pad, decoder_input)


def next_item_examples(histories: list[list[int]]) -> Iterator[tuple[list[int], int]]:
    for items in histories:
        for index in range(1, len(items)):
            yield items[:index], items[index]


class _Step:
    def __init__(self, model, history):
        self.owner = model
        source = torch.tensor([model._source(history)], dtype=torch.long)
        self.memory, self.pad = model.transformer.encode(source)

    def batch(self, prefixes):
        owner = self.owner
        depth = len(prefixes[0])
        inputs = [[1] + [owner.offsets[j] + token for j, token in enumerate(prefix)]
                  for prefix in prefixes]
        tokens = torch.tensor(inputs, dtype=torch.long)
        memory = self.memory.expand(len(prefixes), -1, -1)
        pad = self.pad.expand(len(prefixes), -1)
        logits = owner.transformer.decode(memory, pad, tokens)[:, -1]
        start = owner.offsets[depth]
        return logits[:, start:start + owner.vocab_sizes[depth]]

    def __call__(self, prefix):
        return self.batch([prefix])[0]


class TIGER:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.semantic_ids: dict[int, Code] = {}
        self.item_by_id: dict[Code, int] = {}
        self.levels, self.entries, self.latent_dim = 3, 16, 32
        self.hidden, self.max_history = 64, 20
        self.batch_size, self.learning_rate = 128, .001
        self.rq_epochs, self.ae_epochs = 120, 30
        self.beam_size = 30
        self.threads = 2
        self.verbose = False

    def _source(self, history):
        tokens = [1]
        for item in history[-self.max_history:]:
            if item not in self.semantic_ids:
                raise ValueError(f'History item {item} is not in the fitted catalog')
            tokens.extend(offset + token for offset, token in
                          zip(self.offsets, self.semantic_ids[item]))
        return tokens

    def fit(self, catalog: dict[int, list[float]], histories: list[list[int]],
            epochs: int = 1) -> Self:
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.threads)
        self.semantic_ids, self.item_by_id = {}, {}
        self.training_history = []
        self.ids = sorted(catalog)
        if not self.ids:
            self.tokenizer_stats = {'used_entries': [], 'collision_fraction': 0.0}
            return self
        if epochs < 0:
            raise ValueError('epochs must be nonnegative')
        features = torch.tensor([catalog[item] for item in self.ids], dtype=torch.float32)
        if features.ndim != 2 or not torch.isfinite(features).all():
            raise ValueError('Features must be a finite matrix')
        if features.shape[1] == 0:
            features = torch.zeros(len(catalog), 1)
        entries = min(self.entries, len(catalog))
        self.tokenizer = RQVAE(features.shape[1], self.latent_dim, self.levels, entries)
        optimizer = torch.optim.Adam(self.tokenizer.parameters(), lr=.002)
        for _ in range(self.ae_epochs):
            optimizer.zero_grad()
            reconstruction = self.tokenizer.decoder(self.tokenizer.encoder(features))
            loss = F.mse_loss(reconstruction, features)
            loss.backward()
            optimizer.step()
        self.tokenizer.initialize_codebooks(features)
        for _ in range(self.rq_epochs):
            optimizer.zero_grad()
            reconstruction, _, quantization = self.tokenizer(features)
            loss = F.mse_loss(reconstruction, features) + quantization
            loss.backward()
            optimizer.step()
        self.tokenizer.eval()
        with torch.no_grad():
            reconstruction, codes, quantization = self.tokenizer(features)
        base_codes = {item: tuple(code) for item, code in zip(self.ids, codes.tolist())}
        counts = Counter(base_codes.values())
        colliding_items = sum(count for count in counts.values() if count > 1)
        self.semantic_ids = make_semantic_ids(base_codes)
        self.item_by_id = {code: item for item, code in self.semantic_ids.items()}
        self.tokenizer_stats = {
            'levels': self.levels, 'entries_per_level': entries,
            'used_entries': [int(codes[:, j].unique().numel()) for j in range(self.levels)],
            'collision_fraction': colliding_items / len(catalog),
            'colliding_items': colliding_items,
            'max_collision_group': max(counts.values()),
            'reconstruction_mse': float(F.mse_loss(reconstruction, features)),
        }
        self.code_length = self.levels + 1
        self.vocab_sizes = [entries] * self.levels + [max(counts.values())]
        self.offsets = []
        total = 2
        for size in self.vocab_sizes:
            self.offsets.append(total)
            total += size
        self.transformer = Seq2Seq(total, self.hidden)
        self.children = _catalog_tree(list(self.item_by_id))
        examples = list(next_item_examples(histories))
        self.num_training_examples = len(examples)
        sources = [self._source(history) for history, _ in examples]
        targets = torch.tensor([self.semantic_ids[item] for _, item in examples], dtype=torch.long)
        optimizer = torch.optim.AdamW(self.transformer.parameters(), lr=self.learning_rate,
                                      weight_decay=.0001)
        self.transformer.train()
        for epoch in range(epochs):
            order = torch.randperm(len(examples)).tolist()
            total_loss = 0.0
            for start in range(0, len(order), self.batch_size):
                rows = order[start:start + self.batch_size]
                length = max(len(sources[row]) for row in rows)
                source = torch.tensor([sources[row] + [0] * (length - len(sources[row]))
                                       for row in rows], dtype=torch.long)
                target = targets[rows]
                decoder_input = torch.ones((len(rows), self.code_length), dtype=torch.long)
                for j in range(1, self.code_length):
                    decoder_input[:, j] = target[:, j - 1] + self.offsets[j - 1]
                optimizer.zero_grad()
                logits = self.transformer(source, decoder_input)
                loss = sum(F.cross_entropy(logits[:, j, offset:offset + size], target[:, j])
                           for j, (offset, size) in enumerate(zip(self.offsets, self.vocab_sizes))) / self.code_length
                loss.backward()
                nn.utils.clip_grad_norm_(self.transformer.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.detach()) * len(rows)
            self.training_history.append({'epoch': epoch + 1,
                                          'loss': total_loss / max(1, len(examples))})
            if self.verbose:
                print(self.training_history[-1], file=sys.stderr, flush=True)
        self.transformer.eval()
        return self

    @torch.inference_mode()
    def recommend(self, history: list[int], k: int) -> list[int]:
        if k < 0:
            raise ValueError('k must be nonnegative')
        count = min(k, len(self.item_by_id))
        if count == 0:
            return []
        self.transformer.eval()
        step = _Step(self, history)
        width = min(len(self.item_by_id), max(self.beam_size, count))
        while True:
            codes = _search(step, self.children, self.code_length, width, count)
            if len(codes) >= count:
                return [self.item_by_id[code] for code in codes]
            width = min(len(self.item_by_id), width * 2)

    @torch.inference_mode()
    def trace(self, history, target):
        self.transformer.eval()
        stages = []
        width = min(len(self.item_by_id), max(self.beam_size, min(10, len(self.item_by_id))))
        codes = _search(_Step(self, history), self.children, self.code_length, width, 10, stages)
        code = self.semantic_ids[target]
        return {'target': target, 'code': list(code),
                'ranking': [self.item_by_id[c] for c in codes],
                'prefix_in_beam': [code[:j] in {prefix for prefix, _ in stage}
                                   for j, stage in enumerate(stages, start=1)],
                'beam': [[{'prefix': list(prefix), 'score': score} for prefix, score in stage]
                         for stage in stages]}
