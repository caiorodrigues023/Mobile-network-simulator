# ---------------------------------------------------------------------------
# rng.py — Gerenciamento de Sub-fluxos Aleatórios Independentes (Requisito R9)
# ---------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DynamicRngStreams:
    """
    Conjunto de 6 geradores aleatórios independentes derivados de uma única
    `SeedSequence` mestre (Requisito R9).

    Garante isolamento rigoroso entre subsistemas: ativar ruído de estimação,
    trocar Omni por SMB ou substituir o baseline por uma política neural nunca
    altera a sequência de números consumida pelas trajetórias nem pelo canal.
    """

    seed: int
    init: np.random.Generator
    mobility: np.random.Generator
    shadowing: np.random.Generator
    fading: np.random.Generator
    est_noise: np.random.Generator
    policy: np.random.Generator

    @classmethod
    def from_seed(cls, seed: int) -> DynamicRngStreams:
        """Cria os 6 sub-fluxos independentes a partir de `seed` inteira."""
        seed_int = int(seed)
        children = np.random.SeedSequence(seed_int).spawn(6)
        return cls(
            seed=seed_int,
            init=np.random.default_rng(children[0]),
            mobility=np.random.default_rng(children[1]),
            shadowing=np.random.default_rng(children[2]),
            fading=np.random.default_rng(children[3]),
            est_noise=np.random.default_rng(children[4]),
            policy=np.random.default_rng(children[5]),
        )
