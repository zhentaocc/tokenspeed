# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""An all-greedy sampled-tree verify (``triton_greedy_tree``) accepts what the
top-k route accepts: each live row's best token, lowest id first on ties."""

import pytest
import torch

from tokenspeed.runtime.execution.tree_spec import TreeSpec, TreeSpecConfig
from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.base import (
    CUDA_GRAPH_VARIANT_DEFAULT,
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.triton import (
    _SAMPLE_ROUTE_GUMBEL_TOP_K,
    CUDA_GRAPH_VARIANT_TRITON_GREEDY_TREE,
    CUDA_GRAPH_VARIANT_TRITON_TOP_K,
    CUDA_GRAPH_VARIANT_TRITON_TOP_K_TOP_P,
    TritonSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.sampling.tree_verify import TreeVerifyBatch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

POOL, BS, N = 8, 3, 4
SLOTS = [2, 5, 7]


def _config(vocab: int, draft_tree: bool = True) -> SamplingBackendConfig:
    return SamplingBackendConfig(
        synthetic_acceptance_length=None,
        max_bs=BS,
        max_draft_tokens_per_req=N,
        max_req_pool_size=POOL,
        vocab_size=vocab,
        device="cuda",
        draft_tree=draft_tree,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
    )


def _params(**kwargs) -> SamplingParams:
    sp = SamplingParams(**kwargs)
    sp.resolve_seed("greedy_tree")
    sp.normalize(None)
    return sp


def _prepare(backend, params, first_id: int = 1) -> torch.Tensor:
    # A new params mix needs new admission ids: the backend reloads a slot's
    # params, and recomputes the route, only when its admission id changes.
    backend.prepare_step(
        admission_ids=list(range(first_id, first_id + len(params))),
        request_pool_indices=SLOTS[: len(params)],
        sampling_params_list=params,
        num_tokens_per_req=N,
    )
    return torch.tensor(SLOTS[: len(params)], dtype=torch.int64, device="cuda")


def _batch(parent: list[list[int]], req: torch.Tensor) -> TreeVerifyBatch:
    spec = TreeSpec(
        TreeSpecConfig(topk=2, num_steps=N - 1, num_nodes=N), BS, torch.device("cuda")
    )
    parent_map = torch.full((POOL + 1, N), -1, dtype=torch.int32, device="cuda")
    for slot, row in zip(req.tolist(), parent):
        parent_map[slot] = torch.tensor(row, dtype=torch.int32, device="cuda")
    spec.load_step(
        BS, req, parent_map, torch.zeros(BS * N, dtype=torch.int64, device="cuda")
    )
    return TreeVerifyBatch(
        parents=spec.parent_buf[:BS], depths=spec.depth_buf[:BS], draft_q=None
    )


def test_all_greedy_tree_batches_replay_the_greedy_tree_variant():
    backend = TritonSamplingBackend(_config(512))
    variants = backend.cuda_graph_capture_variants(N)
    assert CUDA_GRAPH_VARIANT_TRITON_GREEDY_TREE in variants
    assert CUDA_GRAPH_VARIANT_TRITON_GREEDY_TREE not in (
        backend.cuda_graph_capture_variants(1)
    )
    assert CUDA_GRAPH_VARIANT_TRITON_GREEDY_TREE not in (
        backend.packed_profile_variants(N)
    )
    # Temperature 0 keeps the model's top_p (0.95): still greedy.
    greedy = _params(temperature=0.0, top_p=0.95)
    _prepare(backend, [greedy] * BS)
    assert backend._greedy_tree
    assert backend.cuda_graph_replay_variant(N) == CUDA_GRAPH_VARIANT_TRITON_GREEDY_TREE
    assert backend.cuda_graph_replay_variant(1) == CUDA_GRAPH_VARIANT_TRITON_TOP_K

    # One sampled row: the top-k routes' verify.
    mixed = [greedy, greedy, _params(temperature=0.8, top_k=40, top_p=0.95)]
    _prepare(backend, mixed, first_id=11)
    assert not backend._greedy_tree
    assert backend.cuda_graph_replay_variant(N) == CUDA_GRAPH_VARIANT_TRITON_TOP_K_TOP_P

    # Capture sets the flag for its variant only, and a real step restores the
    # cached one even when the batch membership did not move.
    backend.prepare_capture_variant(
        bs=BS, num_tokens_per_req=N, variant=CUDA_GRAPH_VARIANT_TRITON_GREEDY_TREE
    )
    assert backend._greedy_tree
    assert backend._sample_route == _SAMPLE_ROUTE_GUMBEL_TOP_K
    backend.prepare_capture_variant(
        bs=BS, num_tokens_per_req=N, variant=CUDA_GRAPH_VARIANT_TRITON_TOP_K
    )
    assert not backend._greedy_tree
    backend.prepare_capture_variant(
        bs=BS, num_tokens_per_req=N, variant=CUDA_GRAPH_VARIANT_TRITON_GREEDY_TREE
    )
    backend.prepare_capture_variant(
        bs=BS, num_tokens_per_req=N, variant=CUDA_GRAPH_VARIANT_DEFAULT
    )
    assert not backend._greedy_tree
    backend.prepare_capture_variant(
        bs=BS, num_tokens_per_req=N, variant=CUDA_GRAPH_VARIANT_TRITON_GREEDY_TREE
    )
    _prepare(backend, mixed, first_id=11)
    assert not backend._greedy_tree
    _prepare(backend, [greedy] * BS, first_id=21)
    assert backend._greedy_tree

    # Without a sampled-tree verify there is no such variant.
    chain = TritonSamplingBackend(_config(512, draft_tree=False))
    assert CUDA_GRAPH_VARIANT_TRITON_GREEDY_TREE not in (
        chain.cuda_graph_capture_variants(N)
    )
    _prepare(chain, [greedy] * BS)
    assert not chain._greedy_tree


@pytest.mark.parametrize("vocab", [512, 151_936, 248_320])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_greedy_tree_verify_matches_the_top_k_route(vocab, seed):
    torch.manual_seed(seed)
    backend = TritonSamplingBackend(_config(vocab))
    req = _prepare(backend, [_params(temperature=0.0, top_p=0.95)] * BS)
    assert backend._greedy_tree
    # bf16 logits tie often; plant ties across block boundaries too, where
    # the lowest id must win.
    logits = (torch.randn(BS * N, vocab, device="cuda") * 4).to(torch.bfloat16)
    for row in range(BS * N):
        top = logits[row].float().max() + 1.0
        ids = torch.randint(0, vocab, (3,), device="cuda")
        logits[row, ids] = top.to(torch.bfloat16)
    target = logits.float().argmax(-1).view(BS, N)  # lowest id among ties
    # Request 0: a root-only verify (a W=0 round's padded rows); request 1: a
    # chain; request 2: siblings, the second holding the root's argmax.
    parent = [[-1, -1, -1, -1], [-1, 0, 1, 2], [-1, 0, 0, 2]]
    tree = _batch(parent, req)
    candidates = torch.randint(0, vocab, (BS, N), dtype=torch.int32, device="cuda")
    candidates[1, 1], candidates[1, 2] = target[1, 0], target[1, 1]
    candidates[1, 3] = (target[1, 2] + 1) % vocab
    candidates[2, 1] = (target[2, 0] + 1) % vocab
    candidates[2, 2] = target[2, 0]
    candidates[2, 3] = target[2, 2]
    offsets = torch.arange(30, 30 + POOL + 1, dtype=torch.int32, device="cuda")

    results = []
    for greedy_tree in (True, False):
        backend._greedy_tree = greedy_tree
        info = SamplingBatchInfo(
            req_pool_indices=req,
            valid_cache_lengths=offsets - 1,
            vocab_size=vocab,
            device="cuda",
        )
        predict, accept = backend.verify(
            LogitsProcessorOutput(next_token_logits=logits.clone()),
            info,
            candidates,
            tree=tree,
        )
        results.append(
            (
                predict.clone(),
                accept.clone(),
                backend.accepted_path(BS, N).clone(),
            )
        )
    (predict, accept, path), (want_predict, want_accept, want_path) = results
    assert accept.tolist() == [1, 3, 3]
    assert path.tolist() == [[0, -1, -1, -1], [0, 1, 2, -1], [0, 2, 3, -1]]
    assert torch.equal(accept, want_accept)
    assert torch.equal(path, want_path)
    for b, nodes in enumerate(([0], [0, 1, 2], [0, 2, 3])):
        for d, node in enumerate(nodes):
            assert int(predict[b * N + d]) == int(target[b, node])
            assert int(want_predict[b * N + d]) == int(target[b, node])
