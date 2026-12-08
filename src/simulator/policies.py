# ---------------------------------------------------------------------------
# policies.py — Interfaces plugáveis de RRM (Mobilidade e Potência — R6, R8)
# ---------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class PolicyObservation:
    """Observação entregue a uma `MobilityPolicy` em cada tick `t`."""

    step_idx: int
    t_s: float
    serving_ap: np.ndarray  # (K,) int64
    serving_beam: np.ndarray  # (K,) int64
    rssi_inst_dbm: np.ndarray  # (K, M, J_eff) float64 — medição bruta com ruído
    rssi_l3_dbm: np.ndarray  # (K, M, J_eff) float64 — medição filtrada L3
    pending_ho: np.ndarray  # (K,) bool — True se há handover em trânsito
    pending_beam: np.ndarray  # (K,) bool — True se há beam switch em trânsito
    sinr_prev_db: np.ndarray  # (K,) float64 — SINR real de t-1 (np.inf em t=0)
    p_tx_dbm: np.ndarray  # (K,) float64 — potência TX atual [dBm]


@dataclass(frozen=True)
class PolicyCommand:
    """Comandos emitidos por uma `MobilityPolicy` para os K UEs no tick `t`."""

    ho_target_ap: np.ndarray  # (K,) int64 (-1 = sem comando)
    ho_target_beam: np.ndarray  # (K,) int64 (-1 = sem comando)
    ho_triggered: np.ndarray  # (K,) bool
    beam_target: np.ndarray  # (K,) int64 (-1 = sem comando intra-AP)
    beam_triggered: np.ndarray  # (K,) bool
    rlf_triggered: np.ndarray  # (K,) bool

    @classmethod
    def noop(cls, K: int) -> PolicyCommand:
        """Retorna um comando vazio (nenhuma troca) para `K` UEs."""
        neg = np.full(K, -1, dtype=np.int64)
        off = np.zeros(K, dtype=bool)
        return cls(
            ho_target_ap=neg.copy(),
            ho_target_beam=neg.copy(),
            ho_triggered=off.copy(),
            beam_target=neg.copy(),
            beam_triggered=off.copy(),
            rlf_triggered=off.copy(),
        )


@runtime_checkable
class MobilityPolicy(Protocol):
    """Contrato plugável para heurísticas baseline e agentes neurais (Parte 2)."""

    def reset(
        self,
        K: int,
        M: int,
        J: int,
        init_ap: np.ndarray,
        init_beam: np.ndarray,
    ) -> None: ...

    def step(self, obs: PolicyObservation) -> PolicyCommand: ...


@runtime_checkable
class PowerPolicy(Protocol):
    """Contrato plugável para controle de potência incremental (Fixed / DPC / Dual-Loop)."""

    def reset(self, K: int, p_init_dbm: np.ndarray) -> None: ...

    def step(
        self,
        sinr_lin: np.ndarray,
        active: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]: ...


class FixedPowerPolicy:
    """Política de potência fixa constante (`p_fixed_dbm` para todos os UEs ativos)."""

    def __init__(self, p_fixed_dbm: float = 30.0) -> None:
        self.p_fixed_dbm = float(p_fixed_dbm)
        self._p_dbm = np.zeros(0, dtype=float)
        self._zero_step = np.zeros(0, dtype=np.int16)

    def reset(self, K: int, p_init_dbm: np.ndarray) -> None:
        _ = p_init_dbm
        self._p_dbm = np.full(int(K), self.p_fixed_dbm, dtype=float)
        self._zero_step = np.zeros(int(K), dtype=np.int16)

    def step(
        self,
        sinr_lin: np.ndarray,
        active: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        _ = sinr_lin, active
        return self._p_dbm, self._zero_step


class ReactiveA3Policy:
    """
    Baseline reativo vetorizado: Evento A3 (histerese + Time-to-Trigger) com
    beam switching intra-AP (SMB) e troca emergencial por RLF opcional.

    Invariantes:
      - Enquanto `obs.pending_ho[k]` for True, novos disparos de HO e de beam
        switching intra-AP ficam bloqueados para o UE `k` e seus contadores
        são zerados até a conclusão da troca.
      - O lag explícito ΔT é aplicado externamente pelo motor dinâmico.
      - Em `t = 0`, `obs.sinr_prev_db` é `np.inf`, impedindo disparo espúrio de RLF.
    """

    def __init__(
        self,
        hysteresis_db: float = 3.0,
        ttt_steps: int = 8,
        beam_hysteresis_db: float = 1.0,
        enable_rlf_ho: bool = False,
        rlf_steps: int = 20,
        outage_sinr_db: float = -10.0,
    ) -> None:
        if hysteresis_db < 0.0:
            raise ValueError(f"hysteresis_db deve ser >= 0, recebido {hysteresis_db}")
        if ttt_steps < 0:
            raise ValueError(f"ttt_steps deve ser >= 0, recebido {ttt_steps}")
        if beam_hysteresis_db < 0.0:
            raise ValueError(f"beam_hysteresis_db deve ser >= 0, recebido {beam_hysteresis_db}")
        if rlf_steps < 1:
            raise ValueError(f"rlf_steps deve ser >= 1, recebido {rlf_steps}")

        self.hysteresis_db = float(hysteresis_db)
        self.ttt_steps = int(ttt_steps)
        self.required_ttt = max(1, self.ttt_steps)
        self.beam_hysteresis_db = float(beam_hysteresis_db)
        self.enable_rlf_ho = bool(enable_rlf_ho)
        self.rlf_steps = int(rlf_steps)
        self.outage_sinr_db = float(outage_sinr_db)

        self._K = 0
        self._M = 0
        self._J = 1
        self._idx_k = np.zeros(0, dtype=np.int64)
        self.cand_ap = np.zeros(0, dtype=np.int64)
        self.ttt_counter = np.zeros(0, dtype=np.int64)
        self.rlf_counter = np.zeros(0, dtype=np.int64)

    def reset(
        self,
        K: int,
        M: int,
        J: int,
        init_ap: np.ndarray,
        init_beam: np.ndarray,
    ) -> None:
        _ = init_ap, init_beam
        self._K = int(K)
        self._M = int(M)
        self._J = int(J)
        self._idx_k = np.arange(self._K, dtype=np.int64)
        self.cand_ap = np.full(self._K, -1, dtype=np.int64)
        self.ttt_counter = np.zeros(self._K, dtype=np.int64)
        self.rlf_counter = np.zeros(self._K, dtype=np.int64)

    def step(self, obs: PolicyObservation) -> PolicyCommand:
        K = self._K
        if K == 0:
            return PolicyCommand.noop(0)

        idx_k = self._idx_k
        serv_ap = obs.serving_ap
        serv_beam = obs.serving_beam
        rssi_l3 = obs.rssi_l3_dbm  # (K, M, J_eff)
        serv_rssi = rssi_l3[idx_k, serv_ap, serv_beam]

        ho_target_ap = np.full(K, -1, dtype=np.int64)
        ho_target_beam = np.full(K, -1, dtype=np.int64)
        ho_triggered = np.zeros(K, dtype=bool)
        rlf_triggered = np.zeros(K, dtype=bool)

        eligible_ho = ~obs.pending_ho

        if self._M > 1:
            if self._J == 1:
                best_beam_per_ap = np.zeros((K, self._M), dtype=np.int64)
                best_rssi_per_ap = rssi_l3[:, :, 0].copy()
            else:
                best_beam_per_ap = np.argmax(rssi_l3, axis=2)
                best_rssi_per_ap = np.take_along_axis(
                    rssi_l3, best_beam_per_ap[:, :, None], axis=2
                )[:, :, 0]

            # Mascara o AP servidor atual para encontrar o melhor candidato vizinho
            best_rssi_per_ap[idx_k, serv_ap] = -np.inf
            best_cand_ap = np.argmax(best_rssi_per_ap, axis=1)
            best_cand_beam = best_beam_per_ap[idx_k, best_cand_ap]
            best_cand_rssi = best_rssi_per_ap[idx_k, best_cand_ap]

            a3_cond = eligible_ho & (best_cand_rssi > serv_rssi + self.hysteresis_db)
            same_cand = a3_cond & (best_cand_ap == self.cand_ap)
            new_cand = a3_cond & (best_cand_ap != self.cand_ap)

            self.ttt_counter = np.where(
                same_cand,
                self.ttt_counter + 1,
                np.where(new_cand, 1, 0),
            )
            self.cand_ap = np.where(a3_cond, best_cand_ap, -1)

            a3_fire = a3_cond & (self.ttt_counter >= self.required_ttt)

            if self.enable_rlf_ho:
                in_outage_prev = eligible_ho & (obs.sinr_prev_db < self.outage_sinr_db)
                self.rlf_counter = np.where(in_outage_prev, self.rlf_counter + 1, 0)
                rlf_triggered = in_outage_prev & (~a3_fire) & (self.rlf_counter >= self.rlf_steps)
            else:
                self.rlf_counter.fill(0)

            ho_triggered = a3_fire | rlf_triggered
            if np.any(ho_triggered):
                ho_target_ap = np.where(ho_triggered, best_cand_ap, -1)
                ho_target_beam = np.where(ho_triggered, best_cand_beam, -1)
                self.cand_ap = np.where(ho_triggered, -1, self.cand_ap)
                self.ttt_counter = np.where(ho_triggered, 0, self.ttt_counter)
                self.rlf_counter = np.where(ho_triggered, 0, self.rlf_counter)
        else:
            self.cand_ap.fill(-1)
            self.ttt_counter.fill(0)
            self.rlf_counter.fill(0)

        # Beam switching intra-AP (somente para J > 1 e sem HO pendente/disparado)
        beam_target = np.full(K, -1, dtype=np.int64)
        beam_triggered = np.zeros(K, dtype=bool)
        if self._J > 1:
            eligible_beam = eligible_ho & (~obs.pending_beam) & (~ho_triggered)
            if np.any(eligible_beam):
                serv_beams_rssi = rssi_l3[idx_k, serv_ap, :]  # (K, J)
                best_b = np.argmax(serv_beams_rssi, axis=1)
                best_b_rssi = serv_beams_rssi[idx_k, best_b]
                beam_triggered = (
                    eligible_beam
                    & (best_b != serv_beam)
                    & (best_b_rssi > serv_rssi + self.beam_hysteresis_db)
                )
                if np.any(beam_triggered):
                    beam_target = np.where(beam_triggered, best_b, -1)

        return PolicyCommand(
            ho_target_ap=ho_target_ap,
            ho_target_beam=ho_target_beam,
            ho_triggered=ho_triggered,
            beam_target=beam_target,
            beam_triggered=beam_triggered,
            rlf_triggered=rlf_triggered,
        )
