import itertools
import math

import pytest
import torch

from submission import (TIGER, RQVAE, Seq2Seq, beam_search,
                        make_semantic_ids, next_item_examples, residual_quantize)


def test_residual_quantization_and_ties():
    x = torch.tensor([[1.], [3.]])
    books = torch.tensor([[[0.], [2.]], [[0.], [1.]]])
    codes, result = residual_quantize(x, books)
    assert codes.dtype == torch.long
    assert codes.tolist() == [[0, 1], [1, 1]]
    assert result.tolist() == [[1.], [3.]]


def test_collision_suffix_is_numeric_and_reversible():
    result = make_semantic_ids({123: (1, 2), 9: (1, 2), 2: (1, 2), 11: (0, 0)})
    assert result == {2: (1, 2, 0), 9: (1, 2, 1), 123: (1, 2, 2), 11: (0, 0, 0)}
    assert len(set(result.values())) == 4


def test_beam_normalizes_over_the_whole_vocabulary():
    logits = {(): [0., 0.], (0,): [0., 8.], (1,): [0., 0.]}
    result = beam_search(lambda p: torch.tensor(logits[p]), [(0, 0), (1, 0)], 2, 2)
    assert result == [(1, 0), (0, 0)]


def test_beam_matches_exhaustive_search_and_lexicographic_ties():
    codes = list(itertools.product(range(2), repeat=3))
    step = lambda p: torch.tensor([float(sum(p)), .7])
    def score(code):
        return sum(float(step(code[:j]).log_softmax(-1)[token]) for j, token in enumerate(code))
    expected = sorted(codes, key=lambda code: (-score(code), code))
    assert beam_search(step, codes, 8, 8) == expected
    assert beam_search(lambda p: torch.zeros(3), list(reversed(codes)), 8, 8) == codes
    assert beam_search(step, codes, 8, 0) == []
    assert beam_search(step, [], 8, 10) == []


def test_quantizer_gradients_and_straight_through():
    torch.manual_seed(7)
    model = RQVAE(3, 4, 2, 3)
    x = torch.randn(5, 3, requires_grad=True)
    reconstruction, codes, quantization = model(x)
    assert codes.shape == (5, 2) and quantization.ndim == 0
    reconstruction.square().mean().backward()
    assert model.encoder[0].weight.grad.abs().sum() > 0
    assert model.codebooks.grad is None
    model.zero_grad()
    _, _, quantization = model(x)
    quantization.backward()
    assert model.codebooks.grad.abs().sum() > 0


def test_transformer_uses_history_and_decoder_is_causal():
    torch.manual_seed(7)
    model = Seq2Seq(12, 8).eval()
    source = torch.tensor([[1, 2, 3], [1, 2, 4]])
    with torch.inference_mode():
        output = model(source, torch.tensor([[1, 5, 6], [1, 5, 6]]))
        changed = model(source, torch.tensor([[1, 7, 8], [1, 7, 8]]))
    assert not torch.equal(output[0], output[1])
    torch.testing.assert_close(output[:, 0], changed[:, 0])


def test_fit_uses_all_nonempty_prefixes_and_returns_catalog_items():
    catalog = {123: [0., 0.], 2: [1., 0.], 11: [0., 1.]}
    histories = [[2, 11, 123, 2], [], [123]]
    assert list(next_item_examples(histories)) == [([2], 11), ([2, 11], 123), ([2, 11, 123], 2)]
    model = TIGER(7)
    model.ae_epochs, model.rq_epochs, model.hidden = 2, 3, 8
    model.beam_size = 1
    assert model.fit(catalog, histories, epochs=2) is model
    assert model.num_training_examples == 3
    for history in [[], [2], [123] * 100]:
        for k in [0, 1, 2, 3, 10]:
            ranked = model.recommend(history, k)
            assert len(ranked) == len(set(ranked)) == min(k, len(catalog))
            assert set(ranked) <= catalog.keys()
    assert set(model.recommend([2, 11, 123], 10)) == set(catalog)
    with pytest.raises(ValueError):
        model.recommend([], -1)
    model.fit({}, [], epochs=1)
    assert model.recommend([], 10) == []


def test_catalog_without_metadata_columns():
    model = TIGER(7)
    model.ae_epochs, model.rq_epochs, model.hidden = 1, 1, 8
    model.fit({2: [], 11: []}, [[2, 11]], epochs=1)
    assert set(model.recommend([], 10)) == {2, 11}
    assert math.isfinite(model.tokenizer_stats['reconstruction_mse'])
