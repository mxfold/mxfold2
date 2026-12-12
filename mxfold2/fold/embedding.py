from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from mxfold2 import nucleosides
from mxfold2.nucleosides import normalize_seq

RDLogger.logger().setLevel(RDLogger.CRITICAL)


class OneHotEmbedding(nn.Module):
    def __init__(self, ksize: int = 0) -> None:
        super(OneHotEmbedding, self).__init__()
        self.n_out = 4
        self.ksize = ksize
        eye = np.identity(4, dtype=np.float32)
        zero = np.zeros(4, dtype=np.float32)
        self.onehot: defaultdict[str, np.ndarray] = defaultdict(
            lambda: np.ones(4, dtype=np.float32) / 4,
            {
                "A": eye[0],
                "C": eye[1],
                "G": eye[2],
                "T": eye[3],
                "U": eye[3],
                "0": zero,
            },
        )

    def encode(self, seq: str) -> np.ndarray:
        encoded = [self.onehot[s] for s in normalize_seq(seq)]
        stacked = np.vstack(encoded)
        return stacked.transpose()

    def pad_all(self, seq: list[str], pad_size: int) -> list[str]:
        pad = "n" * pad_size
        seq = [pad + s + pad for s in seq]
        l = max([len(s) for s in seq])
        seq = [s + "0" * (l - len(s)) for s in seq]
        return seq

    def forward(self, seq: list[str]) -> torch.Tensor:
        seq2 = self.pad_all(seq, self.ksize // 2)
        seq3 = [self.encode(s) for s in seq2]
        return torch.from_numpy(np.stack(seq3))  # pylint: disable=no-member


class SparseEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super(SparseEmbedding, self).__init__()
        self.n_out = dim
        self.embedding = nn.Embedding(6, dim, padding_idx=0)
        self.vocb = defaultdict(
            lambda: 5, {"0": 0, "A": 1, "C": 2, "G": 3, "T": 4, "U": 4}
        )

    def forward(self, seq: list[str]) -> torch.Tensor:
        seq2 = torch.LongTensor([[self.vocb[c] for c in normalize_seq(s)] for s in seq])
        seq3 = seq2.to(self.embedding.weight.device)
        return self.embedding(seq3).transpose(1, 2)


class ExtendedSparseEmbedding(nn.Module):
    """Extended SparseEmbedding for modified nucleosides.

    Supports standard bases (A, C, G, U/T) plus modified bases defined in nucleosides.py.
    Vocabulary is dynamically built from supported_nucleosides:
    - 0: padding
    - 1-4: a, c, g, u/t (standard bases, fixed)
    - 5~: modified bases (dynamically added from supported_nucleosides)
    - last: unknown
    """

    def __init__(self, dim: int) -> None:
        super(ExtendedSparseEmbedding, self).__init__()
        self.n_out = dim

        # Standard bases (fixed IDs, uppercase since normalize_seq uppercases them)
        self._unknown_id = 5  # temporary, will be updated
        self.vocab: defaultdict[str, int] = defaultdict(lambda: self._unknown_id)
        self.vocab.update({"0": 0, "A": 1, "C": 2, "G": 3, "U": 4, "T": 4})

        # Dynamically add modified bases from active nucleoside dictionary
        next_id = 5
        for code in nucleosides.active_nucleosides.keys():
            if code not in self.vocab:  # use code as-is (case-sensitive)
                self.vocab[code] = next_id
                next_id += 1

        # unknown ID is the last
        self._unknown_id = next_id
        self.vocab.default_factory = lambda: self._unknown_id

        # Create Embedding layer with dynamic size
        vocab_size = next_id + 1
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=0)

    def forward(self, seq: list[str]) -> torch.Tensor:
        seq2 = torch.LongTensor(
            [[self.vocab[c] for c in normalize_seq(s)] for s in seq]
        )
        seq3 = seq2.to(self.embedding.weight.device)
        return self.embedding(seq3).transpose(1, 2)


class ECFPEmbedding(nn.Module):
    def __init__(self, dim: int, radius: int = 2, nbits: int = 1024) -> None:
        super(ECFPEmbedding, self).__init__()
        self.n_out = dim
        self.linear = nn.Linear(nbits, dim)
        em = {}
        fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
        for v in nucleosides.active_nucleosides.values():
            m = Chem.MolFromSmiles(v.smiles)
            if m is None:
                m = Chem.MolFromSmiles(v.smiles, sanitize=False)
                if m is not None:
                    Chem.SanitizeMol(
                        m,
                        Chem.SanitizeFlags.SANITIZE_ALL
                        ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
                    )
            if m is None:
                continue
            x = fpgen.GetFingerprint(m)
            em[v.code] = np.array(list(x), dtype=np.float32)
        em["0"] = np.zeros_like(em["A"])
        self.embedding = defaultdict(
            lambda: (em["A"] + em["C"] + em["G"] + em["U"]) / 4, em
        )

    def encode(self, seq: str) -> np.ndarray:
        encoded = [self.embedding[s] for s in normalize_seq(seq)]
        stacked = np.vstack(encoded)
        return stacked.transpose()  # (nbits, len)

    def pad_all(self, seq: list[str], pad_size: int) -> list[str]:
        pad = "n" * pad_size
        seq = [pad + s + pad for s in seq]
        l = max([len(s) for s in seq])
        seq = [s + "0" * (l - len(s)) for s in seq]
        return seq

    def forward(self, seq: list[str]) -> torch.Tensor:
        padded = self.pad_all(seq, 0)
        encoded_list = [self.encode(s) for s in padded]
        tensor = torch.from_numpy(np.stack(encoded_list))  # (B, nbits, L)
        tensor = tensor.to(self.linear.weight.device)
        B, _, L = tensor.shape
        tensor = tensor.transpose(1, 2)  # (B, L, nbits)
        tensor = tensor.reshape(B * L, -1)  # (B * L, nbits)
        tensor = self.linear(tensor)  # (B * L, dim)
        tensor = tensor.reshape(B, L, -1)  # (B, L, dim)
        return tensor.transpose(1, 2)  # (B, dim, L)
