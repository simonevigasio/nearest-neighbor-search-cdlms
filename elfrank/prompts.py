"""Exact one-token neighbourhoods of an XSum validation prompt.

Candidate 0 is the base prompt p. Candidate k >= 1 replaces the token at one editable position by
one allowed vocabulary id. Length, prompt boundary, masks and all other ids are preserved, and
the edited ids are passed to the encoder directly (no detokenize/retokenize round trip).
"""

from __future__ import annotations

import numpy as np

from . import assets

N_EMBED = 32128   # T5 embedding rows (tokenizer has 32100 pieces; 32100..32127 are unused)


def allowed_ids(tokenizer) -> np.ndarray:
    """Ordinary vocabulary ids: everything except pad, eos, unk, sentinels and unused rows."""
    excluded = set(int(i) for i in tokenizer.all_special_ids)                 # pad 0, eos 1, unk 2, sentinels
    excluded |= {i for i in range(len(tokenizer), N_EMBED)}                     # unused embedding rows
    sent = [tokenizer.convert_tokens_to_ids(f"<extra_id_{j}>") for j in range(100)]
    excluded |= set(int(i) for i in sent)
    ids = np.array([i for i in range(N_EMBED) if i not in excluded], dtype=np.int64)
    return ids


def editable_positions(ids: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.isin(ids, allowed))


def select_passages(table, tokenizer, n: int, seed: int, max_input_length: int, min_editable: int = 8,
                    exclude: list[int] | None = None) -> list[dict]:
    """Seeded selection: a permutation of the validation rows; keep the first n that qualify."""
    allowed = allowed_ids(tokenizer)
    perm = np.random.default_rng(seed).permutation(table.num_rows)
    out = []
    for row in perm:
        row = int(row)
        if exclude and row in exclude:
            continue
        ids = assets.cond_ids(table, row, max_input_length)
        ed = editable_positions(ids, allowed)
        if len(ed) < min_editable:
            continue
        out.append(dict(row=row, dataset_index=int(table.column("index")[row].as_py()), prompt_length=len(ids),
                        n_editable=int(len(ed)), truncated=bool(len(table.column("condition_input_ids")[row]) > max_input_length),
                        ends_with_eos=bool(ids[-1] == tokenizer.eos_token_id)))
        if len(out) == n:
            break
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} passages qualify")
    return out


class Candidates:
    """Candidate prompts of one passage, enumerated lazily (works for the exhaustive set too).

    groups: 0 = base prompt; j+1 = mutants at the j-th sampled/enumerated position.
    """

    def __init__(self, base_ids: np.ndarray, positions: np.ndarray, replacements: list[np.ndarray], mode: str):
        self.base = np.asarray(base_ids, dtype=np.int64)
        self.positions = np.asarray(positions, dtype=np.int64)
        self.replacements = [np.asarray(r, dtype=np.int64) for r in replacements]
        self.mode = mode
        self.counts = np.array([len(r) for r in self.replacements], dtype=np.int64)
        self.offsets = np.concatenate([[1], 1 + np.cumsum(self.counts)])
        for p, r in zip(self.positions, self.replacements):
            assert self.base[p] not in r and len(np.unique(r)) == len(r)

    @classmethod
    def build(cls, base_ids, tokenizer, mode: str, seed: int, n_positions: int = 8, n_replacements: int = 16,
              positions: list[int] | str | None = None):
        allowed = allowed_ids(tokenizer)
        ed = editable_positions(base_ids, allowed)
        rng = np.random.default_rng(seed)
        if mode == "pilot":
            pos = np.sort(rng.choice(ed, size=n_positions, replace=False))
            reps = []
            for p in pos:
                pool = allowed[allowed != base_ids[p]]
                reps.append(np.sort(rng.choice(pool, size=n_replacements, replace=False)))
        elif mode == "exhaustive":
            if positions in (None, "all"):
                pos = ed
            else:
                pos = np.asarray(positions, dtype=np.int64)
                assert np.isin(pos, ed).all(), "requested positions must be editable"
            reps = [allowed[allowed != base_ids[p]] for p in pos]
        else:
            raise ValueError(mode)
        return cls(base_ids, pos, reps, mode)

    def __len__(self) -> int:
        return int(self.offsets[-1])

    @property
    def n_groups(self) -> int:
        return 1 + len(self.positions)

    def locate(self, k: int) -> tuple[int, int]:
        """(group, replacement index); group 0 is the base prompt."""
        if k == 0:
            return 0, -1
        j = int(np.searchsorted(self.offsets, k, side="right") - 1)
        return j + 1, int(k - self.offsets[j])

    def groups(self, ks: np.ndarray) -> np.ndarray:
        ks = np.asarray(ks)
        g = np.searchsorted(self.offsets, ks, side="right")
        return np.where(ks == 0, 0, g).astype(np.int64)

    def ids(self, ks) -> np.ndarray:
        ks = np.atleast_1d(np.asarray(ks))
        out = np.repeat(self.base[None, :], len(ks), axis=0)
        for i, k in enumerate(ks):
            g, r = self.locate(int(k))
            if g:
                out[i, self.positions[g - 1]] = self.replacements[g - 1][r]
        return out

    def describe(self, k: int, tokenizer=None) -> dict:
        g, r = self.locate(k)
        if g == 0:
            return dict(k=0, group=0, position=None, original=None, replacement=None)
        p = int(self.positions[g - 1])
        d = dict(k=int(k), group=g, position=p, original=int(self.base[p]),
                 replacement=int(self.replacements[g - 1][r]))
        if tokenizer is not None:
            d.update(original_piece=tokenizer.convert_ids_to_tokens(d["original"]),
                     replacement_piece=tokenizer.convert_ids_to_tokens(d["replacement"]))
        return d

    def to_json(self) -> dict:
        return dict(mode=self.mode, K=len(self), base_ids=self.base.tolist(), positions=self.positions.tolist(),
                    replacements=[r.tolist() for r in self.replacements] if self.mode == "pilot" else
                    "all allowed ids except the original token",
                    counts=self.counts.tolist())
