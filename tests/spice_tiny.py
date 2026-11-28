"""Tiny random Qwen3-MoE checkpoints and raw traces for Phase 1 tests (CPU, seconds)."""
import json
from pathlib import Path

import numpy as np
import torch

TINY = dict(vocab_size=97, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, moe_intermediate_size=16, intermediate_size=48,
            num_experts=8, num_experts_per_tok=2, norm_topk_prob=True, rms_norm_eps=1e-6,
            max_position_embeddings=512)


def hf_model(seed=0, **overrides):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    torch.manual_seed(seed)
    config = Qwen3MoeConfig(**{**TINY, **overrides}, rope_theta=10000.0)
    model = Qwen3MoeForCausalLM(config).eval()
    with torch.no_grad():  # HF zero-inits some params; make every weight informative
        for name, p in model.named_parameters():
            if 'norm' in name:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) * (0.5 / p.shape[-1] ** 0.5))
    return model


def save_checkpoint(model, directory, fused=False):
    """Write config.json and safetensors; per-expert keys like the released Qwen3 checkpoints."""
    from safetensors.torch import save_file
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = model.config.to_dict()
    config['rope_theta'] = 10000.0
    (directory / 'config.json').write_text(json.dumps(config))
    tensors = {}
    for name, value in model.state_dict().items():
        value = value.detach().clone().contiguous()
        if name.endswith('mlp.experts.gate_up_proj') and not fused:
            prefix = name.removesuffix('gate_up_proj')
            gate, up = value.chunk(2, dim=1)
            for e in range(value.shape[0]):
                tensors[f'{prefix}{e}.gate_proj.weight'] = gate[e].contiguous()
                tensors[f'{prefix}{e}.up_proj.weight'] = up[e].contiguous()
        elif name.endswith('mlp.experts.down_proj') and not fused:
            prefix = name.removesuffix('down_proj')
            for e in range(value.shape[0]):
                tensors[f'{prefix}{e}.down_proj.weight'] = value[e].contiguous()
        elif name != 'lm_head.weight':
            tensors[name] = value
    save_file(tensors, str(directory / 'model.safetensors'))
    return directory


def hf_pass(model, context, tokens):
    """HF reference for one verification pass: inputs entering each layer and router logits."""
    ids = torch.tensor([list(context) + list(tokens)])
    with torch.no_grad():
        out = model(ids, output_hidden_states=True, output_router_logits=True)
    n = len(tokens)
    layers = model.config.num_hidden_layers
    states = torch.stack([out.hidden_states[l][0, -n:] for l in range(layers)])        # entering layers
    logits = torch.stack([out.router_logits[l].view(-1, model.config.num_experts)[-n:] for l in range(layers)])
    return states, logits


def hf_routing(model, context, tokens):
    """(len(tokens), L, k) top-k experts the reference model routes each token to."""
    _, logits = hf_pass(model, context, tokens)
    k = model.config.num_experts_per_tok
    return torch.topk(logits.softmax(-1), k, dim=-1).indices.permute(1, 0, 2).numpy()


def make_collection(model, root, requests, seed=0, partial=True):
    """Synthetic raw collection + matching merged-dataset arrays.

    Each request: a random prompt, then verification passes [accepted token, draft, draft]
    with 0-2 drafts accepted. Like vLLM's traces, recorded positions run ahead of the
    true ones (the counter advances by the pass length, whatever is accepted).
    Returns dataset dict(attempt_ids, prompt_ids, request_ids, target_positions =
    recorded positions, routing, splits, true_positions) with one row per full pass.
    """
    rng = np.random.default_rng(seed)
    vocab = model.config.vocab_size
    keys = ('attempt_ids', 'prompt_ids', 'request_ids', 'target_positions', 'routing', 'splits', 'true_positions')
    rows = {k: [] for k in keys}
    for r, split in enumerate(requests):
        prompt = rng.integers(0, vocab, rng.integers(4, 8)).tolist()
        sequence, passes = list(prompt), [(0, prompt, hf_routing(model, [], prompt))]
        recorded = len(prompt)
        for i in range(rng.integers(3, 6)):
            ids = [int(rng.integers(vocab))] + rng.integers(0, vocab, 2).tolist()
            if partial and i == 1:
                ids = ids[:2]                       # a partial verification, not a dataset row
            routing = hf_routing(model, sequence, ids)
            passes.append((recorded, ids, routing))
            if len(ids) == 3:
                for key, value in (('attempt_ids', f'att{r:029d}'), ('prompt_ids', f'p{r}'),
                                   ('request_ids', f'req{r}'), ('target_positions', recorded),
                                   ('routing', routing), ('splits', split), ('true_positions', len(sequence))):
                    rows[key].append(value)
            accept = int(rng.integers(0, len(ids)))           # drafts accepted
            sequence += ids[:accept + 1]
            recorded += len(ids)
        bonus = int(rng.integers(vocab))
        ids = [bonus] + rng.integers(0, vocab, 2).tolist()
        passes.append((recorded, ids, hf_routing(model, sequence, ids)))
        if r % 2:   # odd requests: the final pass ran after the budget, its first token not returned
            write_attempt(root, f'p{r}', f'att{r:029d}', f'req{r}', prompt, passes, sequence[len(prompt):])
            for key, value in (('attempt_ids', f'att{r:029d}'), ('prompt_ids', f'p{r}'),
                               ('request_ids', f'req{r}'), ('target_positions', recorded),
                               ('routing', passes[-1][2]), ('splits', split), ('true_positions', len(sequence))):
                rows[key].append(value)
            continue
        sequence.append(bonus)
        write_attempt(root, f'p{r}', f'att{r:029d}', f'req{r}', prompt, passes, sequence[len(prompt):])
    return {k: np.asarray(v) for k, v in rows.items()}


def write_attempt(root, prompt_id, attempt_id, request_id, prompt, passes, outputs):
    """Raw collection layout: attempts/<prompt>/<attempt>/{raw_routing,draft_traces,result.json}.

    passes: list of (recorded position, input_ids, routing (len, L, k)); the first is the prefill.
    """
    directory = Path(root) / 'attempts' / prompt_id / attempt_id
    for sub in ('raw_routing', 'draft_traces'):
        (directory / sub).mkdir(parents=True, exist_ok=True)
    for i, (position, ids, routing) in enumerate(passes):
        np.savez(directory / 'raw_routing' / f'step_{i:032x}.npz', request_ids=np.array([request_id]),
                 token_starts=np.array([position]), input_ids=np.asarray(ids, np.int64),
                 routing=np.asarray(routing, np.int32), query_start_loc=np.array([0, len(ids)]))
    (directory / 'result.json').write_text(json.dumps(
        {'prompt_token_ids': list(prompt), 'token_ids': [int(t) for t in outputs]}))
    return directory
