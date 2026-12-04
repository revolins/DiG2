"""Start a model with MORE domains from a trained checkpoint (`general.init_from`).

The domain roster sets the first axis of a few tensors (the domain embedding table, the
structural-prototype bank, the per-domain vocabulary masks), so a checkpoint trained on five
domains does not strict-load into a six-domain model. `load_weights_widened` builds the mapping
BY DOMAIN NAME, never by index:

  * every tensor that is not domain-indexed must have exactly the same shape and is copied;
  * `domain_emb_table.weight`: each old domain's row is copied to that domain's new row; a new
    domain is seeded from its parent's row (`general.init_from_parent`, e.g. {moses: zinc}) plus
    a small jitter orthogonal to the parent, so the two rows start distinct but the new domain
    initially behaves like its parent; the learned CFG null row is placed at the NEW end;
  * `domain_prototypes` (an EMA bank, updated every training step): old rows copied, new rows
    seeded from the parent;
  * `_train_domain_x_valid` / `_train_domain_e_valid` (vocabulary masks V_d): the freshly built
    model computes these from the training data, including the new domain's row, so they are
    KEPT, and every old domain's row is asserted equal to the checkpoint's. A mismatch means the
    data or vocabulary changed under the checkpoint, and loading refuses.

Anything else whose shape differs is an error: no tensor is ever silently reinterpreted.
"""
from typing import Dict, List, Mapping

import torch

from dig2.checkpoint import read_checkpoint

# key -> (has trailing CFG-null row, how the new rows are filled)
_DOMAIN_ROW_TENSORS = {
    "domain_emb_table.weight": (True, "parent+jitter"),
    "domain_prototypes": (False, "parent"),
    "_train_domain_x_valid": (False, "keep_model"),
    "_train_domain_e_valid": (False, "keep_model"),
}


def _orthogonal_jitter(parent: torch.Tensor, n: int, scale: float, generator) -> torch.Tensor:
    """`n` mutually orthogonal directions, each orthogonal to `parent`, of norm scale*||parent||."""
    d = parent.numel()
    g = torch.randn(n, d, generator=generator, dtype=torch.float32)
    pn = parent.float().reshape(1, d)
    pn = pn / (pn.norm() + 1e-12)
    g = g - (g @ pn.T) * pn
    q, _ = torch.linalg.qr(g.T)
    q = q.T[:n]
    q = q / (q.norm(dim=1, keepdim=True) + 1e-12)
    return (q * scale * parent.float().norm()).to(parent.dtype)


def widen_state_dict(old_sd: Mapping[str, torch.Tensor], model_sd: Mapping[str, torch.Tensor],
                     old_domains: List[str], new_domains: List[str], parent: Mapping[str, str],
                     jitter: float = 0.10, seed: int = 0) -> Dict[str, torch.Tensor]:
    """The state_dict to strict-load into the wider model (see module docstring)."""
    if len(set(new_domains)) != len(new_domains) or len(set(old_domains)) != len(old_domains):
        raise ValueError(f"duplicate domain names: old {old_domains}, new {new_domains}")
    dropped = [d for d in old_domains if d not in new_domains]
    if dropped:
        raise ValueError(f"init_from can only ADD domains; {dropped} would be dropped")
    old_idx = {d: i for i, d in enumerate(old_domains)}
    src = {}
    for d in new_domains:
        p = d if d in old_idx else parent.get(d)
        if p is None or p not in old_idx:
            raise ValueError(f"new domain {d!r} needs a parent among {old_domains} in "
                             f"general.init_from_parent (got {p!r})")
        src[d] = p
    missing = sorted(set(model_sd) - set(old_sd))
    unexpected = sorted(set(old_sd) - set(model_sd))
    if missing or unexpected:
        raise ValueError(f"key mismatch: missing {missing[:8]}, unexpected {unexpected[:8]}")

    gen = torch.Generator().manual_seed(int(seed))
    n_old, n_new = len(old_domains), len(new_domains)
    out = {}
    for k, ref in model_sd.items():
        val = old_sd[k]
        if k not in _DOMAIN_ROW_TENSORS:
            if tuple(val.shape) != tuple(ref.shape):
                raise ValueError(f"{k}: checkpoint {tuple(val.shape)} vs model {tuple(ref.shape)} "
                                 "and it is not a domain-indexed tensor")
            out[k] = val
            continue
        has_null, mode = _DOMAIN_ROW_TENSORS[k]
        if has_null:  # the null row exists only under cfg_null_mode=learned
            has_null = bool(val.shape[0] == n_old + 1)
        exp_old, exp_new = n_old + has_null, n_new + has_null
        if val.shape[0] != exp_old or ref.shape[0] != exp_new or val.shape[1:] != ref.shape[1:]:
            raise ValueError(f"{k}: checkpoint {tuple(val.shape)} / model {tuple(ref.shape)} do not "
                             f"match {n_old} -> {n_new} domains (null row: {has_null})")
        if mode == "keep_model":
            for d in old_domains:
                if not torch.equal(ref[new_domains.index(d)].cpu(), val[old_idx[d]].cpu()):
                    raise ValueError(f"{k}[{d}]: the vocabulary mask built from the data differs "
                                     "from the checkpoint's -- the data or vocabulary changed")
            out[k] = ref.detach().clone().cpu()
            continue
        new = torch.empty((exp_new,) + tuple(val.shape[1:]), dtype=val.dtype)
        for i, d in enumerate(new_domains):
            new[i] = val[old_idx[src[d]]]
        if mode == "parent+jitter":
            for p in sorted(set(src[d] for d in new_domains if d not in old_idx)):
                rows = [i for i, d in enumerate(new_domains) if d not in old_idx and src[d] == p]
                new[rows] = new[rows] + _orthogonal_jitter(val[old_idx[p]], len(rows), jitter, gen)
        if has_null:
            new[n_new] = val[n_old]
        out[k] = new
    return out


def load_weights_widened(model, path, old_domains: List[str], new_domains: List[str],
                         parent: Mapping[str, str], jitter: float = 0.10, seed: int = 0) -> int:
    old_sd, _ = read_checkpoint(path)
    sd = widen_state_dict(old_sd, model.state_dict(), list(old_domains), list(new_domains),
                          dict(parent), jitter=jitter, seed=seed)
    model.load_state_dict(sd, strict=True)
    emb = sd.get("domain_emb_table.weight")
    for d in new_domains:
        if d not in old_domains:
            p = parent[d]
            line = f"[dig2] init_from: new domain {d!r} seeded from {p!r}"
            if emb is not None:
                a, b = emb[new_domains.index(d)].float(), emb[new_domains.index(p)].float()
                line += f" (emb cosine {torch.nn.functional.cosine_similarity(a, b, dim=0):.4f})"
            print(line, flush=True)
    return len(sd)
