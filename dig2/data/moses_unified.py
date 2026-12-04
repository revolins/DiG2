"""MOSES as a domain of the multi-domain (unified) loader.

The standalone loader (`dig2/data/moses.py`) keeps aromatic bonds. 47.4% of MOSES bonds are
aromatic as distributed, and the shared edge vocabulary (`SEMANTIC_EDGE_VOCAB`, Se = 5) has no
AROMATIC token, so this loader KEKULIZES every molecule (`Chem.Kekulize(mol,
clearAromaticFlags=True)`), exactly as `dig2/data/zinc.py` does. MOSES then shares ZINC's edge
map [0, 2, 3, 4] verbatim and the edge vocabulary is unchanged.

MOSES is parsed from SMILES without hydrogens (0 explicit H atoms in the train split), and its
7 atom types C, N, O, F, S, Cl, Br are all in `SEMANTIC_NODE_VOCAB`, so the node vocabulary and
`dataset.unified.schema_version` are unchanged too. Sizes: 8-27 heavy atoms, p50 22 -- a
ZINC-scale distribution (ZINC 6-38, p50 23), with no overlap with QM9.

Split sizes are FIXED: a seeded subsample of 250,000 train and 25,000 val/test molecules. The
full train split (1,584,663) is ~7x ZINC250k; the node-budget sampler draws domains uniformly,
so a larger domain gets no more gradient, only a bigger RAM cache. The caps are constants (not
config) because the unified manifest is keyed by domain names alone: a configurable cap would
let a second run silently reuse the first run's row counts.
"""
import os
import os.path as osp
import shutil
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType as BT
from torch_geometric.data import Data, InMemoryDataset, download_url
from tqdm import tqdm

from dig2.data.abstract_dataset import AbstractDatasetInfos

# ORDER IS LOAD-BEARING: it must be ascending in global semantic index. The pipeline builds the
# global->local atom map from the domain's SORTED valid-node mask, so a non-ascending decoder
# silently permutes atom types at decode time (sulfur decoded as fluorine, no error anywhere).
MOSES_ATOM_DECODER: List[str] = ["C", "N", "O", "F", "S", "Cl", "Br"]
MOSES_TO_SEMANTIC_NODE = [2, 3, 4, 5, 7, 8, 9]  # C=2, N=3, O=4, F=5, S=7, Cl=8, Br=9
if MOSES_TO_SEMANTIC_NODE != sorted(MOSES_TO_SEMANTIC_NODE):
    raise ValueError("MOSES_TO_SEMANTIC_NODE must be ascending in global semantic index")

MAX_TRAIN = 250_000
MAX_EVAL = 25_000
SUBSAMPLE_SEED = 43

_BONDS = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2}
_TYPES = {a: i for i, a in enumerate(MOSES_ATOM_DECODER)}

# Same sources and the same split convention as dig2/data/moses.py: val = test_scaffolds.csv,
# test = test.csv.
_URLS = {
    "train_moses.csv": "https://media.githubusercontent.com/media/molecularsets/moses/master/data/train.csv",
    "val_moses.csv": "https://media.githubusercontent.com/media/molecularsets/moses/master/data/test_scaffolds.csv",
    "test_moses.csv": "https://media.githubusercontent.com/media/molecularsets/moses/master/data/test.csv",
}
SPLIT_FILES = {"train": "train_moses.csv", "val": "val_moses.csv", "test": "test_moses.csv"}


class RemoveYTransform:
    def __call__(self, data, return_y=False):
        if return_y:
            return torch.zeros((1, 0), dtype=torch.float)
        data.y = torch.zeros((1, 0), dtype=torch.float)
        return data


def subsample(smiles: np.ndarray, cap: int) -> np.ndarray:
    """The seeded subsample shared by the graphs and every SMILES reference set."""
    if cap > 0 and len(smiles) > cap:
        keep = np.sort(np.random.default_rng(SUBSAMPLE_SEED).choice(len(smiles), size=cap, replace=False))
        return smiles[keep]
    return smiles


def smiles_to_data(smile: str, idx: int):
    """One kekulized, hydrogen-free molecule as a PyG Data, or None if it cannot be represented
    without an aromatic token or uses an atom outside MOSES_ATOM_DECODER."""
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        return None
    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Exception:
        return None
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    if any(s not in _TYPES for s in syms):
        return None
    n = mol.GetNumAtoms()
    row, col, edge_type = [], [], []
    for bond in mol.GetBonds():
        bt = bond.GetBondType()
        if bt not in _BONDS:
            return None
        s, e = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        row += [s, e]
        col += [e, s]
        edge_type += 2 * [_BONDS[bt] + 1]
    edge_index = torch.tensor([row, col], dtype=torch.long)
    edge_attr = F.one_hot(torch.tensor(edge_type, dtype=torch.long), num_classes=len(_BONDS) + 1).float()
    perm = (edge_index[0] * n + edge_index[1]).argsort()
    x = F.one_hot(torch.tensor([_TYPES[s] for s in syms]), num_classes=len(_TYPES)).float()
    return Data(x=x, edge_index=edge_index[:, perm], edge_attr=edge_attr[perm],
                y=torch.zeros((1, 0), dtype=torch.float), idx=idx)


class MOSESUnifiedDataset(InMemoryDataset):
    """Kekulized, hydrogen-free MOSES split (signature mirrors `zinc.ZINCDataset`)."""

    def __init__(self, root: str, split: str = "train", remove_h: bool = True, aromatic: bool = False,
                 transform=None, pre_transform=None, pre_filter=None):
        assert split in SPLIT_FILES, split
        if aromatic:
            raise ValueError("moses_unified kekulizes: the shared edge vocabulary has no AROMATIC "
                             "token (Se=5), so aromatic=True cannot be honoured.")
        if not remove_h:
            raise ValueError("moses_unified has no hydrogen-bearing variant: MOSES SMILES carry no "
                             "explicit hydrogens.")
        self.split = split
        self.file_idx = {"train": 0, "val": 1, "test": 2}[split]
        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[self.file_idx], weights_only=False)

    @property
    def raw_file_names(self):
        return [SPLIT_FILES[s] for s in ("train", "val", "test")]

    @property
    def processed_dir(self):
        # Vocabulary order and caps are in the directory name, so a copy built under a different
        # decoder or cap is never reused.
        tag = "".join(a.lower()[0] for a in MOSES_ATOM_DECODER)
        return osp.join(self.root, f"processed_kek_{tag}_t{MAX_TRAIN}_e{MAX_EVAL}")

    @property
    def processed_file_names(self):
        return ["train.pt", "val.pt", "test.pt"]

    def download(self):
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, url in _URLS.items():
            dst = osp.join(self.raw_dir, name)
            if osp.exists(dst):
                continue
            path = download_url(url, self.raw_dir)
            shutil.move(path, dst)

    def process(self):
        RDLogger.DisableLog("rdApp.*")
        os.makedirs(self.processed_dir, exist_ok=True)
        for split in ("train", "val", "test"):
            smiles = pd.read_csv(osp.join(self.raw_dir, SPLIT_FILES[split]))["SMILES"].values
            smiles = subsample(smiles, MAX_TRAIN if split == "train" else MAX_EVAL)
            data_list, skipped = [], 0
            for i, s in enumerate(tqdm(smiles, desc=f"moses_unified {split}")):
                d = smiles_to_data(s, i)
                if d is None:
                    skipped += 1
                    continue
                if self.pre_filter is not None and not self.pre_filter(d):
                    continue
                if self.pre_transform is not None:
                    d = self.pre_transform(d)
                data_list.append(d)
            print(f"[moses_unified] {split}: kept {len(data_list)}, skipped {skipped}", flush=True)
            torch.save(self.collate(data_list), osp.join(self.processed_dir, f"{split}.pt"))


# Measured on the 250,000-molecule kekulized train subsample (0 skipped). Literals because the
# unified pipeline builds infos with datamodule=None. Cross-check: valency and edge histograms
# agree with ZINC's (zinc.py) to the second decimal, which is what says aromatic bonds did not
# leak through as SINGLE.
_N_NODES = torch.tensor([
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.6e-05,
    6.4e-05, 8.4e-05, 1.20e-04, 4.88e-04, 2.384e-03, 3.484e-03, 6.816e-03, 2.3936e-02,
    5.5088e-02, 1.10976e-01, 1.22252e-01, 1.28028e-01, 1.44588e-01, 1.49696e-01,
    1.42516e-01, 9.1484e-02, 1.7952e-02, 8.0e-06,
])
#                     C         N         O         F         S        Cl        Br
_NODE_TYPES = torch.tensor([0.722101, 0.136393, 0.103859, 0.014195, 0.016463, 0.005441, 0.001547])
#                     no_edge   SINGLE    DOUBLE    TRIPLE
_EDGE_TYPES = torch.tensor([0.897329, 0.074176, 0.028144, 0.000351])
_VALENCY = torch.zeros(3 * 27 - 2)
_VALENCY[0:8] = torch.tensor([0.0, 0.106119, 0.294083, 0.355405, 0.239402, 0.0, 0.004991, 0.0])


class MOSESUnifiedinfos(AbstractDatasetInfos):
    """Mirrors `zinc.ZINCinfos` (datamodule=None path)."""

    def __init__(self, datamodule, cfg, recompute_statistics=False):
        self.remove_h = True
        self.aromatic = False
        self.need_to_strip = False
        self.compute_fcd = bool(getattr(cfg.dataset, "compute_fcd", False))
        self.compute_moses_metrics = bool(getattr(cfg.dataset, "compute_moses_metrics", False))
        self.name = "moses"
        self.atom_decoder = list(MOSES_ATOM_DECODER)
        self.atom_encoder = {a: i for i, a in enumerate(self.atom_decoder)}
        self.num_atom_types = len(self.atom_decoder)
        self.valencies = [4, 3, 2, 1, 6, 1, 1]
        self.atom_weights = {0: 12, 1: 14, 2: 16, 3: 19, 4: 32.0, 5: 35.5, 6: 80}
        self.max_n_nodes = 27
        self.max_weight = 500
        self.n_nodes = _N_NODES.clone()
        self.node_types = _NODE_TYPES.clone()
        self.edge_types = _EDGE_TYPES.clone()
        self.valency_distribution = _VALENCY.clone()
        self.complete_infos(n_nodes=self.n_nodes, node_types=self.node_types)
