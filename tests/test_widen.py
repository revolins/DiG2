"""dig2/widen.py: name-keyed widening of a checkpoint to a larger domain roster (no data, no GPU)."""
import pytest
import torch

from dig2.widen import widen_state_dict

OLD = ["planar", "sbm", "tree", "qm9", "zinc"]
NEW = OLD + ["moses"]


def _sd(domains, null=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = len(domains)
    return {
        "domain_emb_table.weight": torch.randn(n + int(null), 32, generator=g),
        "domain_prototypes": torch.randn(n, 32, generator=g),
        "_train_domain_x_valid": torch.rand(n, 11, generator=g) > 0.5,
        "_train_domain_e_valid": torch.rand(n, 5, generator=g) > 0.5,
        "model.w": torch.randn(4, 4, generator=g),
    }


def _model_sd(old):
    m = _sd(NEW, seed=1)
    for k in ("_train_domain_x_valid", "_train_domain_e_valid"):  # data agrees on old domains
        m[k][: len(OLD)] = old[k]
    return m


def test_rows_by_name_parent_seed_and_null_row():
    old = _sd(OLD)
    m = _model_sd(old)
    out = widen_state_dict(old, m, OLD, NEW, {"moses": "zinc"})
    E, Eo = out["domain_emb_table.weight"], old["domain_emb_table.weight"]
    assert torch.equal(E[:5], Eo[:5])
    assert torch.equal(E[6], Eo[5])                          # null row moves to the new end
    d = E[5] - Eo[4]
    assert abs(float(d @ Eo[4])) < 1e-4                      # jitter orthogonal to the parent
    assert torch.isclose(d.norm(), 0.10 * Eo[4].norm(), rtol=1e-4)
    assert torch.equal(out["domain_prototypes"][5], old["domain_prototypes"][4])
    assert torch.equal(out["_train_domain_x_valid"], m["_train_domain_x_valid"])  # data's masks kept
    assert torch.equal(out["model.w"], old["model.w"])


def test_reordered_roster_is_by_name():
    old = _sd(OLD)
    new = ["moses"] + OLD[::-1]
    m = _sd(new, seed=1)
    for k in ("_train_domain_x_valid", "_train_domain_e_valid"):
        for d in OLD:
            m[k][new.index(d)] = old[k][OLD.index(d)]
    out = widen_state_dict(old, m, OLD, new, {"moses": "zinc"})
    for d in OLD:
        assert torch.equal(out["domain_emb_table.weight"][new.index(d)],
                           old["domain_emb_table.weight"][OLD.index(d)])


def test_same_roster_is_identity():
    old = _sd(OLD)
    out = widen_state_dict(old, {k: v.clone() for k, v in old.items()}, OLD, OLD, {})
    assert all(torch.equal(out[k], old[k]) for k in old)


@pytest.mark.parametrize("case", ["no_parent", "mask_changed", "shape_changed", "drop"])
def test_refusals(case):
    old = _sd(OLD)
    m = _model_sd(old)
    parent, new = {"moses": "zinc"}, NEW
    if case == "no_parent":
        parent = {}
    elif case == "mask_changed":
        m["_train_domain_x_valid"][3] = ~m["_train_domain_x_valid"][3]
    elif case == "shape_changed":
        m["model.w"] = torch.zeros(4, 5)
    elif case == "drop":
        new = OLD[:4] + ["moses"]
        m = _sd(new, seed=1)
    with pytest.raises(ValueError):
        widen_state_dict(old, m, OLD, new, parent)


def test_release_checkpoint_widens(tmp_path):
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "checkpoints" / "dig2.ckpt"
    if not p.exists():
        pytest.skip("release checkpoint not present")
    from dig2.checkpoint import read_checkpoint
    sd, _ = read_checkpoint(p)
    m = {k: v.clone() for k, v in sd.items()}
    m["domain_emb_table.weight"] = torch.zeros(7, sd["domain_emb_table.weight"].shape[1])
    m["domain_prototypes"] = torch.zeros(6, sd["domain_prototypes"].shape[1])
    for k in ("_train_domain_x_valid", "_train_domain_e_valid"):
        m[k] = torch.cat([sd[k], torch.zeros(1, sd[k].shape[1], dtype=sd[k].dtype)])
    out = widen_state_dict(sd, m, OLD, NEW, {"moses": "zinc"})
    assert out["domain_emb_table.weight"].shape[0] == 7
