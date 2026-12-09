# ---------------------------------------------------------------------------
# dynamic_sim.py — Motor Dinâmico Passo a Passo de Longa Duração (R1, R4, R6, R8)
# ---------------------------------------------------------------------------

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

import numpy as np

from .allocation import attach_AP_UE
from .antennas import omni_gains, smb_gains
from .channel import compute_ar1_coefficients, init_dynamic_channel, step_dynamic_channel
from .metrics import calculate_sinr_vector, evaluate_physical_kpis
from .mobility import init_mobility_state, step_mobility_state
from .policies import (
    FixedPowerPolicy,
    MobilityPolicy,
    PolicyObservation,
    PowerPolicy,
    ReactiveA3Policy,
)
from .rng import DynamicRngStreams
from .runner import distribute_aps_xy
from .schemas import DynamicSimConfig

# Metadados padronizados das colunas dos tensores (alinhados com Passo 3 / R7)
SERV_RSSI_COLUMNS: tuple[str, ...] = ("rssi_inst_serv_dbm", "rssi_l3_serv_dbm")
KPI_COLUMNS: tuple[str, ...] = (
    "x_m",
    "y_m",
    "heading_rad",
    "rx_useful_dbm",
    "interf_dbm",
    "sinr_db",
    "se_bps_hz",
    "p_tx_dbm",
    "beam_gain_db",
)
ACTION_COLUMNS: tuple[str, ...] = (
    "cmd_ho_target_ap",
    "cmd_beam_target",
    "cmd_power_step",
    "pending_ho_flag",
    "expert_best_ap",
    "expert_best_beam",
)
EVENT_COLUMNS: tuple[str, ...] = (
    "outage",
    "ho_triggered",
    "ho_completed",
    "beam_triggered",
    "beam_switch",
    "ping_pong",
    "rlf_triggered",
)

_TEN_OVER_LN10: float = float(10.0 / np.log(10.0))
_LN10_OVER_TEN: float = float(np.log(10.0) / 10.0)
_LIN_FLOOR: float = 1e-30


def _dbm_to_w(p_dbm: np.ndarray) -> np.ndarray:
    return np.exp((p_dbm - 30.0) * _LN10_OVER_TEN)


def _w_to_dbm(p_w: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(p_w, _LIN_FLOOR)) * _TEN_OVER_LN10 + 30.0


def _lin_to_db(val: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(val, _LIN_FLOOR)) * _TEN_OVER_LN10


def compute_instantaneous_ee_bits_j(
    se_bps_hz: np.ndarray,
    p_tx_dbm: np.ndarray,
    b_total_hz: float,
    *,
    p_tx_w: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Calcula a Eficiência Energética instantânea em bits/Joule:
        EE = (SE [bit/s/Hz] * B [Hz]) / P_tx [W]

    Retorna exatamente ``0.0`` onde ``P_tx <= 0`` (ou ``p_tx_dbm`` não finito,
    como UEs bloqueados no Dual-Loop), evitando ``inf`` e ``nan``.
    """
    se = np.asarray(se_bps_hz, dtype=np.float64)
    if p_tx_w is not None:
        p_w = np.asarray(p_tx_w, dtype=np.float64)
    else:
        p_dbm = np.asarray(p_tx_dbm, dtype=np.float64)
        p_w = np.zeros_like(p_dbm, dtype=np.float64)
        safe = np.isfinite(p_dbm) & (p_dbm < 3000.0)
        p_w[safe] = _dbm_to_w(p_dbm[safe])

    cap_bps = np.where(np.isfinite(se), np.maximum(se, 0.0) * float(b_total_hz), 0.0)
    valid = np.isfinite(p_w) & (p_w > 0.0)
    out_shape = np.broadcast_shapes(cap_bps.shape, p_w.shape)
    out = np.zeros(out_shape, dtype=np.float64)
    np.divide(cap_bps, p_w, out=out, where=valid)
    return out


@dataclass
class DynamicSimResult:
    """
    Resultado em memória de uma execução do motor dinâmico.

    Quando `config.save_logs=False`, os tensores temporais permanecem `None`
    para economizar RAM, mantendo `summary_kpis` e os estados finais preenchidos.
    """

    config: DynamicSimConfig
    ap_xy: np.ndarray  # (M, 2) float64
    summary_kpis: dict[str, Any]
    # Tensores temporais (compatíveis com exportação .npz do Passo 3)
    t_s: Optional[np.ndarray] = None  # (T_log,) float32
    states_rssi_ap: Optional[np.ndarray] = None  # (T_log, K, M) float32 — RSSI L3
    states_rssi_serv_beams: Optional[np.ndarray] = None  # (T_log, K, J_eff) float32 — RSSI L3
    states_serv_rssi: Optional[np.ndarray] = None  # (T_log, K, 2) float32 — [inst, L3]
    states_idx: Optional[np.ndarray] = None  # (T_log, K, 2 + M) int16
    kpis: Optional[np.ndarray] = None  # (T_log, K, 9) float32
    actions: Optional[np.ndarray] = None  # (T_log, K, 6) int16
    events: Optional[np.ndarray] = None  # (T_log, K, 7) uint8
    states_rssi_ap_raw: Optional[np.ndarray] = None  # (T_log, K, M) float32 se log_raw_rssi=True
    # Estados físicos finais (leves — úteis para diagnóstico e validação de R9)
    final_xy: Optional[np.ndarray] = None  # (K, 2) float64
    final_heading_rad: Optional[np.ndarray] = None  # (K,) float64
    final_z_shad: Optional[np.ndarray] = None  # (K, M) float64
    final_h_ray: Optional[np.ndarray] = None  # (K, M) complex128
    final_serving_ap: Optional[np.ndarray] = None  # (K,) int64
    final_serving_beam: Optional[np.ndarray] = None  # (K,) int64


def _build_default_mobility_policy(config: DynamicSimConfig) -> MobilityPolicy:
    return ReactiveA3Policy(
        hysteresis_db=config.hysteresis_db,
        ttt_steps=config.ttt_steps,
        beam_hysteresis_db=config.beam_hysteresis_db,
        enable_rlf_ho=config.enable_rlf_ho,
        rlf_steps=config.rlf_steps,
        outage_sinr_db=config.outage_sinr_db,
    )


def _build_default_power_policy(config: DynamicSimConfig) -> PowerPolicy:
    if config.power_mode == "fixed":
        return FixedPowerPolicy(p_fixed_dbm=config.p_fixed_dbm)
    raise NotImplementedError(
        f"power_mode={config.power_mode!r} incremental ainda não implementado "
        "(previsto para a Fase 3); utilize power_mode='fixed' ou forneça uma PowerPolicy."
    )


def run_dynamic_simulation(
    config: DynamicSimConfig,
    mobility_policy: Optional[MobilityPolicy] = None,
    power_policy: Optional[PowerPolicy] = None,
    ap_xy: Optional[np.ndarray] = None,
    init_xy: Optional[np.ndarray] = None,
    init_heading_rad: Optional[np.ndarray] = None,
    init_serving_ap: Optional[np.ndarray] = None,
    init_serving_beam: Optional[np.ndarray] = None,
) -> DynamicSimResult:
    """
    Executa a simulação dinâmica passo a passo (N = 1 canal único, interferência
    co-canal em uplink) mantendo apenas o instante atual `(K, M, J_eff)` em RAM.

    Ordem causal de cada tick `t = 0 .. n_steps - 1`:
      1. Evolução física (`t > 0`): mobilidade 2D + canal AR-1 (Neper / Jakes).
      2. Matriz de ganho real `(K, M, J_eff)` via `omni_gains` ou `smb_gains`.
      3. Efetivação de trocas agendadas cujo timer zerou (`HO` tem precedência e
         cancela qualquer `pending_beam` antigo do mesmo UE).
      4. Medição imperfeita (piloto TDD fixo + ruído gaussiano + filtro L3) e
         rótulo `Expert` sem lag/ruído (`"large_scale"` ou `"instant"`).
      5. Decisão RRM (`mobility_policy.step`):
           - Se `ho_lag_steps == 0`, aplica o HO **neste mesmo tick `t`**;
           - Se `ho_lag_steps > 0`, agenda para efetivar em `t + ho_lag_steps`
             (e cancela qualquer `pending_beam` em trânsito do UE).
         *(Análogo para `beam_lag_steps` em beam switching intra-AP.)*
      6. Cálculo de `G_eff` (`linhas = RX, colunas = TX`), SINR real (`calculate_sinr_vector`)
         e KPIs (`evaluate_physical_kpis`), atualizando `sinr_prev_db`.
      7. Atualização dos acumuladores pós-warm-up e gravação dos logs (se `save_logs`).
      8. Decremento dos timers de lag e passo da `power_policy`.
    """
    K = config.K
    M = config.M
    J_eff = config.j_eff
    dt_s = config.dt_s
    n_steps = config.n_steps
    warmup_steps = config.warmup_steps
    log_stride = config.log_stride
    p_noise = config.noise_power_w
    p_ref_dbm = config.effective_p_ref_dbm
    ho_lag_steps = config.ho_lag_steps
    beam_lag_steps = config.beam_lag_steps
    meas_stride = config.meas_stride
    pp_steps = config.ping_pong_steps
    l3_alpha = config.l3_alpha
    est_std = config.est_noise_std_db
    is_smb = config.antenna_model == "smb"

    # Geometria dos APs
    if ap_xy is not None:
        ap_coords = np.array(ap_xy, dtype=float, copy=True)
        if ap_coords.shape != (M, 2):
            raise ValueError(f"ap_xy deve ter shape ({M}, 2), recebido {ap_coords.shape}")
    else:
        ap_coords = distribute_aps_xy(M, config.area_m)
    ap_x = ap_coords[None, :, 0]
    ap_y = ap_coords[None, :, 1]

    # Fluxos aleatórios independentes (R9)
    streams = DynamicRngStreams.from_seed(config.seed)

    vel_param: float | np.ndarray = (
        np.asarray(config.mixed_velocities_kmh, dtype=float)
        if config.mixed_velocities_kmh is not None
        else config.velocity_kmh
    )
    mob_state = init_mobility_state(
        K=K,
        ap_xy=ap_coords,
        area_m=config.area_m,
        velocity_kmh=vel_param,
        dt_s=dt_s,
        d_0=config.d_0,
        margin=config.margin_m,
        t_dir_s=config.t_dir_s,
        t_dir_range_s=config.t_dir_range_s,
        init_xy=init_xy,
        init_heading_rad=init_heading_rad,
        rng_init=streams.init,
        rng_mobility=streams.mobility,
    )

    vel_ms_for_ar1: float | np.ndarray = (
        mob_state.speed_ms if config.mixed_velocities_kmh is not None else config.velocity_kmh / 3.6
    )
    rho_s, rho_f = compute_ar1_coefficients(
        velocity_ms=vel_ms_for_ar1,
        dt_s=dt_s,
        d_corr_m=config.d_corr_m,
        carrier_hz=config.carrier_hz,
        rho_s_override=config.rho_s_override,
        rho_f_override=config.rho_f_override,
        abs_jakes=config.abs_jakes,
    )
    ch_state = init_dynamic_channel(
        K=K,
        M=M,
        rho_s=rho_s,
        rho_f=rho_f,
        sigma_x=config.sigma_x,
        sigma_r=config.sigma_r,
        use_shadowing=config.use_shadowing,
        use_rayleigh=config.use_rayleigh,
        rng_shadowing=streams.shadowing,
        rng_fading=streams.fading,
    )

    mob_pol = (
        mobility_policy if mobility_policy is not None else _build_default_mobility_policy(config)
    )
    pwr_pol = power_policy if power_policy is not None else _build_default_power_policy(config)

    # Estado de associação, lag explícito e histórico de ping-pong
    serving_ap = np.zeros(K, dtype=np.int64)
    serving_beam = np.zeros(K, dtype=np.int64)
    prev_ap = np.full(K, -1, dtype=np.int64)
    last_ho_step = np.full(K, -1, dtype=np.int64)

    pending_ho_ap = np.full(K, -1, dtype=np.int64)
    pending_ho_beam = np.full(K, -1, dtype=np.int64)
    pending_ho_timer = np.full(K, -1, dtype=np.int64)

    pending_beam_tgt = np.full(K, -1, dtype=np.int64)
    pending_beam_timer = np.full(K, -1, dtype=np.int64)

    # Em t = 0, sinr_prev_db = +inf impede disparo espúrio de RLF no tick inicial
    sinr_prev_db = np.full(K, np.inf, dtype=float)
    p_tx_dbm = np.full(K, config.p_fixed_dbm, dtype=float)
    pwr_pol.reset(K, p_tx_dbm)
    active_mask = np.ones(K, dtype=bool)
    cmd_power_step = np.zeros(K, dtype=np.int16)

    idx_k = np.arange(K, dtype=np.int64)

    # Pré-alocação de logs (pulada quando save_logs=False)
    save_logs = bool(config.save_logs)
    save_raw = save_logs and bool(config.log_raw_rssi)
    if save_logs:
        t_log = (n_steps + log_stride - 1) // log_stride
        buf_t = np.empty(t_log, dtype=np.float32)
        buf_rssi_ap = np.empty((t_log, K, M), dtype=np.float32)
        buf_rssi_beams = np.empty((t_log, K, J_eff), dtype=np.float32)
        buf_serv_rssi = np.empty((t_log, K, 2), dtype=np.float32)
        buf_idx = np.empty((t_log, K, 2 + M), dtype=np.int16)
        buf_kpis = np.empty((t_log, K, len(KPI_COLUMNS)), dtype=np.float32)
        buf_actions = np.empty((t_log, K, len(ACTION_COLUMNS)), dtype=np.int16)
        buf_events = np.empty((t_log, K, len(EVENT_COLUMNS)), dtype=np.uint8)
        buf_rssi_ap_raw = np.empty((t_log, K, M), dtype=np.float32) if save_raw else None
        log_pos = 0
    else:
        buf_t = buf_rssi_ap = buf_rssi_beams = buf_serv_rssi = None
        buf_idx = buf_kpis = buf_actions = buf_events = buf_rssi_ap_raw = None
        log_pos = 0

    # Acumuladores streaming para summary_kpis (pós-warm-up, independente de save_logs)
    eval_steps = 0
    acc_outage = 0
    acc_sinr_db = 0.0
    acc_se = 0.0
    acc_sum_cap_bps = 0.0
    acc_tot_p_w = 0.0
    acc_ho_trig = 0
    acc_ho_comp = 0
    acc_beam_trig = 0
    acc_beam_sw = 0
    acc_pp = 0
    acc_rlf = 0

    rssi_meas_dbm = np.empty((K, M, J_eff), dtype=float)
    rssi_l3_dbm = np.empty((K, M, J_eff), dtype=float)

    def _apply_handover(
        mask: np.ndarray,
        tgt_ap: np.ndarray,
        tgt_beam: np.ndarray,
        step_now: int,
        ho_comp_out: np.ndarray,
        pp_out: np.ndarray,
    ) -> None:
        ks = np.flatnonzero(mask)
        if ks.size == 0:
            return
        old_aps = serving_ap[ks].copy()
        new_aps = tgt_ap[ks]
        new_beams = tgt_beam[ks]

        is_pp = (
            (pp_steps > 0)
            & (prev_ap[ks] == new_aps)
            & (last_ho_step[ks] >= 0)
            & ((step_now - last_ho_step[ks]) < pp_steps)
        )
        serving_ap[ks] = new_aps
        serving_beam[ks] = new_beams
        prev_ap[ks] = old_aps
        last_ho_step[ks] = step_now

        ho_comp_out[ks] = True
        pp_out[ks] = is_pp

        # Limpa pendências de HO e cancela qualquer beam switch antigo pendente
        pending_ho_ap[ks] = -1
        pending_ho_beam[ks] = -1
        pending_ho_timer[ks] = -1
        pending_beam_tgt[ks] = -1
        pending_beam_timer[ks] = -1

    for t in range(n_steps):
        # 1. Evolução física (t > 0)
        if t > 0:
            step_mobility_state(
                mob_state,
                dt_s=dt_s,
                t_dir_s=config.t_dir_s,
                t_dir_range_s=config.t_dir_range_s,
                p_turn=config.p_turn,
                turn_angle_deg=config.turn_angle_deg,
                turn_angle_mode=config.turn_angle_mode,
                rng_mobility=streams.mobility,
            )
            step_dynamic_channel(
                ch_state,
                rng_shadowing=streams.shadowing,
                rng_fading=streams.fading,
            )

        # 2. Geometria e ganho de canal real (K, M, J_eff)
        dx = mob_state.xy[:, None, 0] - ap_x
        dy = mob_state.xy[:, None, 1] - ap_y
        dists = np.maximum(np.hypot(dx, dy), config.d_0)
        pl = config.k_const / (dists**config.pathloss_exp)

        if is_smb:
            phi = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
            G_ant = smb_gains(phi, L=config.L, J=config.J)
        else:
            G_ant = omni_gains(dists)

        g_large = (ch_state.shad_lin * pl)[:, :, None] * G_ant
        g_real = g_large * ch_state.ray_sq[:, :, None] if config.use_rayleigh else g_large

        # Associação inicial em t = 0 (por grande escala, salvo override explícito)
        if t == 0:
            auto_ap, auto_beam = attach_AP_UE(g_large)
            if init_serving_ap is not None:
                serving_ap[:] = np.asarray(init_serving_ap, dtype=np.int64)
            else:
                serving_ap[:] = auto_ap
            if init_serving_beam is not None:
                serving_beam[:] = np.asarray(init_serving_beam, dtype=np.int64)
            else:
                serving_beam[:] = auto_beam
            mob_pol.reset(K, M, J_eff, serving_ap.copy(), serving_beam.copy())

        ho_completed = np.zeros(K, dtype=bool)
        beam_switched = np.zeros(K, dtype=bool)
        ping_pong = np.zeros(K, dtype=bool)

        # 3. Efetiva trocas agendadas cujo timer chegou a 0 (HO prevalece sobre beam switch)
        ho_due = pending_ho_timer == 0
        if np.any(ho_due):
            _apply_handover(
                ho_due, pending_ho_ap, pending_ho_beam, t, ho_completed, ping_pong
            )

        beam_due = (pending_beam_timer == 0) & (~ho_completed)
        if np.any(beam_due):
            ks_b = np.flatnonzero(beam_due)
            serving_beam[ks_b] = pending_beam_tgt[ks_b]
            pending_beam_tgt[ks_b] = -1
            pending_beam_timer[ks_b] = -1
            beam_switched[ks_b] = True

        # 4. Medição imperfeita (piloto TDD fixo) + filtro L3 + rótulo Expert
        if t == 0 or (t % meas_stride) == 0:
            rssi_true_dbm = p_ref_dbm + _lin_to_db(g_real)
            if est_std > 0.0:
                rssi_meas_dbm = rssi_true_dbm + streams.est_noise.normal(
                    0.0, est_std, size=g_real.shape
                )
            else:
                rssi_meas_dbm = rssi_true_dbm

            if t == 0 or l3_alpha >= 1.0:
                rssi_l3_dbm = rssi_meas_dbm.copy()
            else:
                rssi_l3_dbm = (1.0 - l3_alpha) * rssi_l3_dbm + l3_alpha * rssi_meas_dbm

        if save_logs and config.record_expert:
            g_exp = g_large if config.expert_mode == "large_scale" else g_real
            exp_ap, exp_beam = attach_AP_UE(g_exp)
        else:
            exp_ap = exp_beam = None

        # 5. Decisão da MobilityPolicy (suporte real a ho_lag_ms = 0 e beam_lag_ms = 0)
        pending_ho_mask = pending_ho_timer > 0
        pending_beam_mask = pending_beam_timer > 0
        obs = PolicyObservation(
            step_idx=t,
            t_s=t * dt_s,
            serving_ap=serving_ap,
            serving_beam=serving_beam,
            rssi_inst_dbm=rssi_meas_dbm,
            rssi_l3_dbm=rssi_l3_dbm,
            pending_ho=pending_ho_mask,
            pending_beam=pending_beam_mask,
            sinr_prev_db=sinr_prev_db,
            p_tx_dbm=p_tx_dbm,
        )
        cmd = mob_pol.step(obs)

        valid_ho = (
            np.asarray(cmd.ho_triggered, dtype=bool)
            & (~pending_ho_mask)
            & (cmd.ho_target_ap >= 0)
            & (cmd.ho_target_ap < M)
            & (cmd.ho_target_ap != serving_ap)
        )
        ho_tgt_ap = np.where(valid_ho, cmd.ho_target_ap, -1)
        ho_tgt_beam_raw = np.where(
            (cmd.ho_target_beam >= 0) & (cmd.ho_target_beam < J_eff),
            cmd.ho_target_beam,
            0,
        )
        ho_tgt_beam = np.where(valid_ho, ho_tgt_beam_raw, -1)
        rlf_trig = np.asarray(cmd.rlf_triggered, dtype=bool) & valid_ho

        if np.any(valid_ho):
            if ho_lag_steps == 0:
                _apply_handover(valid_ho, ho_tgt_ap, ho_tgt_beam, t, ho_completed, ping_pong)
            else:
                ks_h = np.flatnonzero(valid_ho)
                pending_ho_ap[ks_h] = ho_tgt_ap[ks_h]
                pending_ho_beam[ks_h] = ho_tgt_beam[ks_h]
                pending_ho_timer[ks_h] = ho_lag_steps
                # Cancela qualquer beam switch pendente ao iniciar HO
                pending_beam_tgt[ks_h] = -1
                pending_beam_timer[ks_h] = -1

        pending_ho_after = pending_ho_timer > 0
        pending_beam_after = pending_beam_timer > 0
        valid_beam = (
            np.asarray(cmd.beam_triggered, dtype=bool)
            & (~pending_ho_after)
            & (~pending_beam_after)
            & (~valid_ho)
            & (cmd.beam_target >= 0)
            & (cmd.beam_target < J_eff)
            & (cmd.beam_target != serving_beam)
        )
        beam_tgt = np.where(valid_beam, cmd.beam_target, -1)

        if np.any(valid_beam):
            if beam_lag_steps == 0:
                ks_bi = np.flatnonzero(valid_beam)
                serving_beam[ks_bi] = beam_tgt[ks_bi]
                beam_switched[ks_bi] = True
            else:
                ks_bl = np.flatnonzero(valid_beam)
                pending_beam_tgt[ks_bl] = beam_tgt[ks_bl]
                pending_beam_timer[ks_bl] = beam_lag_steps

        # 6. Física real do instante t: G_eff[k, i] = ganho do TX i no AP/feixe do RX k
        p_tx_finite = active_mask & np.isfinite(p_tx_dbm) & (p_tx_dbm < 3000.0)
        p_tx_w = np.zeros(K, dtype=float)
        if np.any(p_tx_finite):
            p_tx_w[p_tx_finite] = _dbm_to_w(p_tx_dbm[p_tx_finite])
        G_eff = g_real[:, serving_ap, serving_beam].T  # (K, K) — linhas = RX, colunas = TX
        sinr_lin = calculate_sinr_vector(G_eff, p_tx_w, p_noise)
        se_per_ue, _, sum_cap_bps, tot_p_w, outage_mask = evaluate_physical_kpis(
            sinr_lin,
            p_tx_w,
            config.b_total_hz,
            gamma_min_db=config.outage_sinr_db,
            gamma_max_db=config.gamma_max_db,
            apply_physical_limits=config.apply_physical_limits,
        )
        sinr_db = _lin_to_db(sinr_lin)
        sinr_prev_db = sinr_db

        # 7. Acumuladores pós-warm-up e gravação de logs
        if t >= warmup_steps:
            eval_steps += 1
            acc_outage += int(np.sum(outage_mask))
            acc_sinr_db += float(np.sum(sinr_db))
            acc_se += float(np.sum(se_per_ue))
            acc_sum_cap_bps += float(sum_cap_bps)
            acc_tot_p_w += float(tot_p_w)
            acc_ho_trig += int(np.sum(valid_ho))
            acc_ho_comp += int(np.sum(ho_completed))
            acc_beam_trig += int(np.sum(valid_beam))
            acc_beam_sw += int(np.sum(beam_switched))
            acc_pp += int(np.sum(ping_pong))
            acc_rlf += int(np.sum(rlf_trig))

        if save_logs and (t % log_stride) == 0:
            assert buf_t is not None
            assert buf_rssi_ap is not None
            assert buf_rssi_beams is not None
            assert buf_serv_rssi is not None
            assert buf_idx is not None
            assert buf_kpis is not None
            assert buf_actions is not None
            assert buf_events is not None

            buf_t[log_pos] = t * dt_s
            if J_eff == 1:
                best_b_l3 = np.zeros((K, M), dtype=np.int16)
                buf_rssi_ap[log_pos] = rssi_l3_dbm[:, :, 0]
                if save_raw and buf_rssi_ap_raw is not None:
                    buf_rssi_ap_raw[log_pos] = rssi_meas_dbm[:, :, 0]
            else:
                best_b_l3 = np.argmax(rssi_l3_dbm, axis=2).astype(np.int16)
                buf_rssi_ap[log_pos] = np.take_along_axis(
                    rssi_l3_dbm, best_b_l3[:, :, None], axis=2
                )[:, :, 0]
                if save_raw and buf_rssi_ap_raw is not None:
                    buf_rssi_ap_raw[log_pos] = np.max(rssi_meas_dbm, axis=2)

            buf_rssi_beams[log_pos] = rssi_l3_dbm[idx_k, serving_ap, :]
            buf_serv_rssi[log_pos, :, 0] = rssi_meas_dbm[idx_k, serving_ap, serving_beam]
            buf_serv_rssi[log_pos, :, 1] = rssi_l3_dbm[idx_k, serving_ap, serving_beam]

            buf_idx[log_pos, :, 0] = serving_ap
            buf_idx[log_pos, :, 1] = serving_beam
            buf_idx[log_pos, :, 2:] = best_b_l3

            rx_tot = G_eff @ p_tx_w
            rx_useful = np.diagonal(G_eff) * p_tx_w
            interf_w = np.maximum(rx_tot - rx_useful, 0.0)
            beam_gain_lin = G_ant[idx_k, serving_ap, serving_beam]

            buf_kpis[log_pos, :, 0] = mob_state.xy[:, 0]
            buf_kpis[log_pos, :, 1] = mob_state.xy[:, 1]
            buf_kpis[log_pos, :, 2] = mob_state.heading_rad
            buf_kpis[log_pos, :, 3] = _w_to_dbm(rx_useful)
            buf_kpis[log_pos, :, 4] = _w_to_dbm(interf_w)
            buf_kpis[log_pos, :, 5] = sinr_db
            buf_kpis[log_pos, :, 6] = se_per_ue
            buf_kpis[log_pos, :, 7] = np.where(active_mask, p_tx_dbm, -np.inf)
            buf_kpis[log_pos, :, 8] = _lin_to_db(beam_gain_lin)

            cmd_beam_col = np.where(valid_ho, ho_tgt_beam, beam_tgt)
            buf_actions[log_pos, :, 0] = ho_tgt_ap
            buf_actions[log_pos, :, 1] = cmd_beam_col
            buf_actions[log_pos, :, 2] = cmd_power_step
            buf_actions[log_pos, :, 3] = pending_ho_after.astype(np.int16)
            if exp_ap is not None and exp_beam is not None:
                buf_actions[log_pos, :, 4] = exp_ap
                buf_actions[log_pos, :, 5] = exp_beam
            else:
                buf_actions[log_pos, :, 4] = -1
                buf_actions[log_pos, :, 5] = -1

            buf_events[log_pos, :, 0] = outage_mask
            buf_events[log_pos, :, 1] = valid_ho
            buf_events[log_pos, :, 2] = ho_completed
            buf_events[log_pos, :, 3] = valid_beam
            buf_events[log_pos, :, 4] = beam_switched
            buf_events[log_pos, :, 5] = ping_pong
            buf_events[log_pos, :, 6] = rlf_trig
            log_pos += 1

        # 8. Relógio: decrementa timers pendentes e avança política de potência
        if np.any(pending_ho_timer > 0):
            pending_ho_timer = np.where(pending_ho_timer > 0, pending_ho_timer - 1, pending_ho_timer)
        if np.any(pending_beam_timer > 0):
            pending_beam_timer = np.where(
                pending_beam_timer > 0, pending_beam_timer - 1, pending_beam_timer
            )
        p_tx_dbm, cmd_power_step = pwr_pol.step(sinr_lin, active_mask)

    # Consolidação de KPIs pós-warm-up
    eval_samples = max(1, eval_steps * K)
    eval_duration_s = eval_steps * dt_s
    eval_min = eval_duration_s / 60.0
    mean_sum_cap_bps = acc_sum_cap_bps / max(1, eval_steps)
    mean_sum_cap_mbps = mean_sum_cap_bps / 1e6
    mean_tot_p_w = acc_tot_p_w / max(1, eval_steps)
    ee_bits_j = float(mean_sum_cap_bps / mean_tot_p_w) if mean_tot_p_w > 0.0 else 0.0

    summary_kpis: dict[str, Any] = {
        "n_steps": n_steps,
        "warmup_steps": warmup_steps,
        "eval_steps": eval_steps,
        "eval_duration_s": float(eval_duration_s),
        "K": K,
        "M": M,
        "j_eff": J_eff,
        "outage_rate_pct": float(100.0 * acc_outage / eval_samples),
        "mean_sinr_db": float(acc_sinr_db / eval_samples),
        "mean_se_bps_hz": float(acc_se / eval_samples),
        "mean_sum_capacity_mbps": float(mean_sum_cap_mbps),
        "mean_tx_power_w": float(acc_tot_p_w / eval_samples),
        "energy_efficiency_bits_j": ee_bits_j,
        "energy_efficiency_mbit_j": float(ee_bits_j / 1e6),
        "ho_triggered_total": acc_ho_trig,
        "ho_completed_total": acc_ho_comp,
        "ho_per_ue_per_min": float(acc_ho_comp / (K * eval_min)) if eval_min > 0.0 else 0.0,
        "ping_pong_total": acc_pp,
        "ping_pong_rate_pct": float(100.0 * acc_pp / acc_ho_comp) if acc_ho_comp > 0 else 0.0,
        "beam_triggered_total": acc_beam_trig,
        "beam_switch_total": acc_beam_sw,
        "beam_switch_per_ue_per_min": (
            float(acc_beam_sw / (K * eval_min)) if eval_min > 0.0 else 0.0
        ),
        "rlf_total": acc_rlf,
        "signaling_triggered_total": acc_ho_trig + acc_beam_trig,
        "signaling_completed_total": acc_ho_comp + acc_beam_sw,
    }
    if save_logs and buf_kpis is not None and buf_t is not None:
        valid_log = buf_t >= (warmup_steps * dt_s - 1e-9)
        if np.any(valid_log):
            sinr_eval = buf_kpis[valid_log, :, 5]
            ee_eval = compute_instantaneous_ee_bits_j(
                buf_kpis[valid_log, :, 6],
                buf_kpis[valid_log, :, 7],
                config.b_total_hz,
            )
            summary_kpis["p10_sinr_db"] = float(np.percentile(sinr_eval, 10))
            summary_kpis["p50_sinr_db"] = float(np.percentile(sinr_eval, 50))
            summary_kpis["p10_ee_bits_j"] = float(np.percentile(ee_eval, 10))
            summary_kpis["p50_ee_bits_j"] = float(np.percentile(ee_eval, 50))
        else:
            summary_kpis["p10_sinr_db"] = None
            summary_kpis["p50_sinr_db"] = None
            summary_kpis["p10_ee_bits_j"] = None
            summary_kpis["p50_ee_bits_j"] = None
    else:
        summary_kpis["p10_sinr_db"] = None
        summary_kpis["p50_sinr_db"] = None
        summary_kpis["p10_ee_bits_j"] = None
        summary_kpis["p50_ee_bits_j"] = None

    return DynamicSimResult(
        config=config,
        ap_xy=ap_coords,
        summary_kpis=summary_kpis,
        t_s=buf_t,
        states_rssi_ap=buf_rssi_ap,
        states_rssi_serv_beams=buf_rssi_beams,
        states_serv_rssi=buf_serv_rssi,
        states_idx=buf_idx,
        kpis=buf_kpis,
        actions=buf_actions,
        events=buf_events,
        states_rssi_ap_raw=buf_rssi_ap_raw,
        final_xy=mob_state.xy.copy(),
        final_heading_rad=mob_state.heading_rad.copy(),
        final_z_shad=ch_state.z_shad.copy(),
        final_h_ray=ch_state.h_ray.copy(),
        final_serving_ap=serving_ap.copy(),
        final_serving_beam=serving_beam.copy(),
    )


# ---------------------------------------------------------------------------
# Calibração dinâmica de potência fixa em 2 estágios (Passo 3 — R7)
# ---------------------------------------------------------------------------

_MEAN_KPI_KEYS: tuple[str, ...] = (
    "outage_rate_pct",
    "mean_sinr_db",
    "mean_se_bps_hz",
    "mean_sum_capacity_mbps",
    "mean_tx_power_w",
    "ho_per_ue_per_min",
    "beam_switch_per_ue_per_min",
)

_COUNT_KPI_KEYS: tuple[str, ...] = (
    "ho_triggered_total",
    "ho_completed_total",
    "beam_triggered_total",
    "beam_switch_total",
    "ping_pong_total",
    "rlf_total",
    "signaling_triggered_total",
    "signaling_completed_total",
)


@dataclass
class PowerCalibrationResult:
    """Resultado da busca binária em 2 estágios para calibrar ``p_fixed_dbm``."""

    feasible: bool
    p_tx_dbm: Optional[float]
    outage_rate_pct: float
    outage_at_p_max_pct: float
    target_outage_pct: float
    tol_pp: float
    margin_to_p_max_db: Optional[float]
    coarse_evals: int
    fine_evals: int
    total_evals: int
    elapsed_s: float
    seeds_coarse: tuple[int, ...]
    seeds_fine: tuple[int, ...]
    summary_kpis: dict[str, Any]
    history: list[dict[str, Any]]
    reason: str


def _run_single_calibration_seed(cfg: DynamicSimConfig) -> dict[str, Any]:
    """Worker picklable para avaliação de uma seed sem alocação de logs."""
    return run_dynamic_simulation(cfg).summary_kpis


def _aggregate_seed_kpis(
    kpis_list: list[dict[str, Any]],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    """Consolida ``summary_kpis`` entre múltiplas seeds (``save_logs=False``)."""
    n = len(kpis_list)
    first = kpis_list[0]
    agg: dict[str, Any] = {
        "n_steps": int(first["n_steps"]),
        "warmup_steps": int(first["warmup_steps"]),
        "eval_steps": int(first["eval_steps"]),
        "eval_duration_s": float(first["eval_duration_s"]),
        "K": int(first["K"]),
        "M": int(first["M"]),
        "j_eff": int(first["j_eff"]),
        "n_seeds": n,
        "seeds": list(seeds),
    }
    for key in _MEAN_KPI_KEYS:
        agg[key] = float(np.mean([float(d[key]) for d in kpis_list]))

    K_val = int(first["K"])
    mean_sum_cap_bps = agg["mean_sum_capacity_mbps"] * 1e6
    mean_tot_p_w = agg["mean_tx_power_w"] * K_val
    ee_bits_j = float(mean_sum_cap_bps / mean_tot_p_w) if mean_tot_p_w > 0.0 else 0.0
    agg["energy_efficiency_bits_j"] = ee_bits_j
    agg["energy_efficiency_mbit_j"] = float(ee_bits_j / 1e6)

    for key in _COUNT_KPI_KEYS:
        vals = [int(d[key]) for d in kpis_list]
        agg[key] = vals[0] if n == 1 else float(np.mean(vals))

    tot_ho_comp = sum(int(d["ho_completed_total"]) for d in kpis_list)
    tot_pp = sum(int(d["ping_pong_total"]) for d in kpis_list)
    agg["ping_pong_rate_pct"] = (
        float(100.0 * tot_pp / tot_ho_comp) if tot_ho_comp > 0 else 0.0
    )
    agg["p10_sinr_db"] = None
    agg["p50_sinr_db"] = None
    agg["p10_ee_bits_j"] = None
    agg["p50_ee_bits_j"] = None
    return agg


def calibrate_fixed_power(
    base_config: DynamicSimConfig,
    *,
    target_outage_pct: float = 10.0,
    tol_pp: float = 0.25,
    p_lo_dbm: float = -10.0,
    p_hi_dbm: float = 30.0,
    coarse_t_sim_s: Optional[float] = 60.0,
    fine_t_sim_s: Optional[float] = None,
    coarse_seeds: Optional[Sequence[int]] = None,
    fine_seeds: Optional[Sequence[int]] = None,
    coarse_half_window_db: float = 1.0,
    fine_bracket_pad_db: float = 2.5,
    coarse_max_iters: int = 8,
    fine_max_iters: int = 12,
    min_db_step: float = 0.05,
    viability_margin_pp: float = 2.5,
    eval_fine_p_max: bool = False,
    max_workers: int = 1,
) -> PowerCalibrationResult:
    """
    Calibra ``p_fixed_dbm`` no motor dinâmico real (``save_logs=False``,
    respeitando ``warmup_s``) para atingir ``target_outage_pct ± tol_pp``.

    Fluxo:
      1. Checagem prévia de viabilidade em ``p_hi_dbm`` (padrão ``30.0 dBm``):
         se o outage já ficar acima do alvo (além de ``viability_margin_pp`` no
         estágio grosso, ou acima de ``tol_pp`` no fino), retorna
         ``feasible=False`` imediatamente.
      2. **Estágio grosso** (opcional, se ``coarse_t_sim_s < fine_t_sim_s``):
         busca binária rápida para localizar ``P_tx`` em ``±coarse_half_window_db``.
      3. **Estágio fino:** parte do centro estimado, garante colchete válido
         (expandindo automaticamente até ``[p_lo_dbm, p_hi_dbm]`` se necessário) e
         refina por busca binária até ``|outage - target| <= tol_pp`` ou
         ``hi - lo <= min_db_step``.
    """
    if base_config.power_mode != "fixed":
        raise ValueError(
            f"calibrate_fixed_power requer power_mode='fixed', recebido {base_config.power_mode!r}"
        )
    if p_lo_dbm >= p_hi_dbm:
        raise ValueError(f"p_lo_dbm ({p_lo_dbm}) deve ser < p_hi_dbm ({p_hi_dbm})")
    if not (0.0 < target_outage_pct < 100.0):
        raise ValueError(
            f"target_outage_pct deve estar em (0, 100), recebido {target_outage_pct}"
        )
    if tol_pp < 0.0:
        raise ValueError(f"tol_pp deve ser >= 0, recebido {tol_pp}")
    if min_db_step <= 0.0:
        raise ValueError(f"min_db_step deve ser > 0, recebido {min_db_step}")
    if max_workers < 1:
        raise ValueError(f"max_workers deve ser >= 1, recebido {max_workers}")

    fine_t = float(base_config.t_sim_s if fine_t_sim_s is None else fine_t_sim_s)
    if fine_t <= base_config.warmup_s:
        raise ValueError(
            f"fine_t_sim_s ({fine_t}) deve ser > warmup_s ({base_config.warmup_s})."
        )

    use_coarse = coarse_t_sim_s is not None and float(coarse_t_sim_s) < fine_t
    coarse_t = float(coarse_t_sim_s) if use_coarse and coarse_t_sim_s is not None else fine_t
    if use_coarse and coarse_t <= base_config.warmup_s:
        raise ValueError(
            f"coarse_t_sim_s ({coarse_t}) deve ser > warmup_s ({base_config.warmup_s})."
        )

    seeds_c = tuple(
        int(s) for s in (coarse_seeds if coarse_seeds is not None else (base_config.seed,))
    )
    seeds_f = tuple(
        int(s) for s in (fine_seeds if fine_seeds is not None else (base_config.seed,))
    )
    if not seeds_c or not seeds_f:
        raise ValueError("coarse_seeds e fine_seeds devem conter ao menos 1 seed.")

    t_start = time.perf_counter()
    cache: dict[tuple[str, float], dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    counts = {"coarse": 0, "fine": 0}

    def _eval(stage: str, p_dbm: float) -> dict[str, Any]:
        key = (stage, round(float(p_dbm), 6))
        if key in cache:
            return cache[key]
        t_dur = coarse_t if stage == "coarse" else fine_t
        seeds = seeds_c if stage == "coarse" else seeds_f
        cfgs = [
            replace(
                base_config,
                p_fixed_dbm=float(p_dbm),
                t_sim_s=t_dur,
                seed=s,
                save_logs=False,
                record_expert=False,
            )
            for s in seeds
        ]
        if max_workers > 1 and len(cfgs) > 1:
            with ProcessPoolExecutor(max_workers=min(max_workers, len(cfgs))) as pool:
                per_seed = list(pool.map(_run_single_calibration_seed, cfgs))
        else:
            per_seed = [_run_single_calibration_seed(c) for c in cfgs]

        agg = _aggregate_seed_kpis(per_seed, seeds)
        cache[key] = agg
        counts[stage] += 1
        history.append(
            {
                "stage": stage,
                "p_tx_dbm": float(p_dbm),
                "t_sim_s": t_dur,
                "n_seeds": len(seeds),
                "outage_rate_pct": float(agg["outage_rate_pct"]),
            }
        )
        return agg

    def _finish(
        *,
        feasible: bool,
        p_tx: Optional[float],
        kpis: dict[str, Any],
        out_pmax: float,
        reason: str,
    ) -> PowerCalibrationResult:
        return PowerCalibrationResult(
            feasible=feasible,
            p_tx_dbm=(float(p_tx) if p_tx is not None else None),
            outage_rate_pct=float(kpis["outage_rate_pct"]),
            outage_at_p_max_pct=float(out_pmax),
            target_outage_pct=float(target_outage_pct),
            tol_pp=float(tol_pp),
            margin_to_p_max_db=(float(p_hi_dbm - p_tx) if p_tx is not None else None),
            coarse_evals=counts["coarse"],
            fine_evals=counts["fine"],
            total_evals=counts["coarse"] + counts["fine"],
            elapsed_s=float(time.perf_counter() - t_start),
            seeds_coarse=seeds_c,
            seeds_fine=seeds_f,
            summary_kpis=kpis,
            history=history,
            reason=reason,
        )

    out_pmax_ref: float
    fine_hi_kpis: Optional[dict[str, Any]] = None

    # 1. Checagem rápida de viabilidade em p_hi_dbm (30 dBm por padrão)
    if use_coarse:
        hi_c = _eval("coarse", p_hi_dbm)
        out_hi_c = float(hi_c["outage_rate_pct"])
        out_pmax_ref = out_hi_c
        if out_hi_c > target_outage_pct + tol_pp + viability_margin_pp:
            if eval_fine_p_max:
                fine_hi_kpis = _eval("fine", p_hi_dbm)
                out_pmax_ref = float(fine_hi_kpis["outage_rate_pct"])
                if out_pmax_ref > target_outage_pct + tol_pp:
                    return _finish(
                        feasible=False,
                        p_tx=None,
                        kpis=fine_hi_kpis,
                        out_pmax=out_pmax_ref,
                        reason="outage_above_target_at_p_max",
                    )
            else:
                return _finish(
                    feasible=False,
                    p_tx=None,
                    kpis=hi_c,
                    out_pmax=out_hi_c,
                    reason="outage_above_target_at_p_max_coarse",
                )

        if out_hi_c > target_outage_pct - tol_pp or eval_fine_p_max:
            fine_hi_kpis = _eval("fine", p_hi_dbm)
            out_hi_f = float(fine_hi_kpis["outage_rate_pct"])
            out_pmax_ref = out_hi_f
            if out_hi_f > target_outage_pct + tol_pp:
                return _finish(
                    feasible=False,
                    p_tx=None,
                    kpis=fine_hi_kpis,
                    out_pmax=out_hi_f,
                    reason="outage_above_target_at_p_max",
                )
            if abs(out_hi_f - target_outage_pct) <= tol_pp:
                return _finish(
                    feasible=True,
                    p_tx=p_hi_dbm,
                    kpis=fine_hi_kpis,
                    out_pmax=out_hi_f,
                    reason="converged_at_p_max",
                )

        # 2. Estágio grosso (localiza P_tx em ±coarse_half_window_db)
        lo_c_kpis = _eval("coarse", p_lo_dbm)
        out_lo_c = float(lo_c_kpis["outage_rate_pct"])
        if out_lo_c < target_outage_pct - tol_pp - viability_margin_pp:
            return _finish(
                feasible=False,
                p_tx=None,
                kpis=lo_c_kpis,
                out_pmax=out_pmax_ref,
                reason="outage_below_target_at_p_min_coarse",
            )

        c_lo, c_hi = float(p_lo_dbm), float(p_hi_dbm)
        best_c_p = c_hi
        best_c_err = abs(out_hi_c - target_outage_pct)
        if abs(out_lo_c - target_outage_pct) < best_c_err:
            best_c_p = c_lo
            best_c_err = abs(out_lo_c - target_outage_pct)

        for _ in range(coarse_max_iters):
            if (c_hi - c_lo) <= 2.0 * coarse_half_window_db:
                break
            mid = 0.5 * (c_lo + c_hi)
            mk = _eval("coarse", mid)
            out_m = float(mk["outage_rate_pct"])
            err_m = abs(out_m - target_outage_pct)
            if err_m < best_c_err:
                best_c_p = mid
                best_c_err = err_m
            if out_m > target_outage_pct:
                c_lo = mid
            else:
                c_hi = mid
            if err_m <= 0.5 * tol_pp:
                break

        p_center = best_c_p
    else:
        fine_hi_kpis = _eval("fine", p_hi_dbm)
        out_hi_f = float(fine_hi_kpis["outage_rate_pct"])
        out_pmax_ref = out_hi_f
        if out_hi_f > target_outage_pct + tol_pp:
            return _finish(
                feasible=False,
                p_tx=None,
                kpis=fine_hi_kpis,
                out_pmax=out_hi_f,
                reason="outage_above_target_at_p_max",
            )
        if abs(out_hi_f - target_outage_pct) <= tol_pp:
            return _finish(
                feasible=True,
                p_tx=p_hi_dbm,
                kpis=fine_hi_kpis,
                out_pmax=out_hi_f,
                reason="converged_at_p_max",
            )
        p_center = 0.5 * (p_lo_dbm + p_hi_dbm)

    # 3. Estágio fino (avalia p_center primeiro e garante colchete válido)
    best_f_p = float(p_hi_dbm) if fine_hi_kpis is not None else float(p_center)
    best_f_kpis = fine_hi_kpis

    def _track_fine(p_val: float, kpis: dict[str, Any]) -> None:
        nonlocal best_f_p, best_f_kpis
        if best_f_kpis is None or abs(float(kpis["outage_rate_pct"]) - target_outage_pct) < abs(
            float(best_f_kpis["outage_rate_pct"]) - target_outage_pct
        ):
            best_f_p = float(p_val)
            best_f_kpis = kpis

    if use_coarse:
        center_kpis = _eval("fine", p_center)
        _track_fine(p_center, center_kpis)
        out_center = float(center_kpis["outage_rate_pct"])
        if abs(out_center - target_outage_pct) <= tol_pp:
            return _finish(
                feasible=True,
                p_tx=p_center,
                kpis=center_kpis,
                out_pmax=out_pmax_ref,
                reason="converged",
            )

        pad = max(float(fine_bracket_pad_db), float(min_db_step))
        if out_center > target_outage_pct:
            f_lo = p_center
            f_hi = min(p_hi_dbm, p_center + pad)
            while True:
                hk = _eval("fine", f_hi)
                _track_fine(f_hi, hk)
                out_hk = float(hk["outage_rate_pct"])
                if abs(f_hi - p_hi_dbm) <= 1e-9:
                    out_pmax_ref = out_hk
                if abs(out_hk - target_outage_pct) <= tol_pp:
                    return _finish(
                        feasible=True,
                        p_tx=f_hi,
                        kpis=hk,
                        out_pmax=out_pmax_ref,
                        reason="converged",
                    )
                if out_hk <= target_outage_pct:
                    break
                if abs(f_hi - p_hi_dbm) <= 1e-9:
                    return _finish(
                        feasible=False,
                        p_tx=None,
                        kpis=hk,
                        out_pmax=out_hk,
                        reason="outage_above_target_at_p_max",
                    )
                f_lo = f_hi
                pad *= 2.0
                f_hi = min(p_hi_dbm, f_hi + pad)
        else:
            f_hi = p_center
            f_lo = max(p_lo_dbm, p_center - pad)
            while True:
                lk = _eval("fine", f_lo)
                _track_fine(f_lo, lk)
                out_lk = float(lk["outage_rate_pct"])
                if abs(out_lk - target_outage_pct) <= tol_pp:
                    return _finish(
                        feasible=True,
                        p_tx=f_lo,
                        kpis=lk,
                        out_pmax=out_pmax_ref,
                        reason="converged",
                    )
                if out_lk >= target_outage_pct:
                    break
                if abs(f_lo - p_lo_dbm) <= 1e-9:
                    return _finish(
                        feasible=False,
                        p_tx=None,
                        kpis=lk,
                        out_pmax=out_pmax_ref,
                        reason="outage_below_target_at_p_min",
                    )
                f_hi = f_lo
                pad *= 2.0
                f_lo = max(p_lo_dbm, f_lo - pad)
    else:
        lo_kpis = _eval("fine", p_lo_dbm)
        _track_fine(p_lo_dbm, lo_kpis)
        out_lo = float(lo_kpis["outage_rate_pct"])
        if abs(out_lo - target_outage_pct) <= tol_pp:
            return _finish(
                feasible=True,
                p_tx=p_lo_dbm,
                kpis=lo_kpis,
                out_pmax=out_pmax_ref,
                reason="converged_at_p_min",
            )
        if out_lo < target_outage_pct - tol_pp:
            return _finish(
                feasible=False,
                p_tx=None,
                kpis=lo_kpis,
                out_pmax=out_pmax_ref,
                reason="outage_below_target_at_p_min",
            )
        f_lo, f_hi = float(p_lo_dbm), float(p_hi_dbm)

    reason = "max_iters_or_min_step"
    for _ in range(fine_max_iters):
        if (f_hi - f_lo) <= min_db_step:
            reason = "min_db_step_reached"
            break
        mid = 0.5 * (f_lo + f_hi)
        mk = _eval("fine", mid)
        _track_fine(mid, mk)
        out_m = float(mk["outage_rate_pct"])
        if abs(out_m - target_outage_pct) <= tol_pp:
            reason = "converged"
            break
        if out_m > target_outage_pct:
            f_lo = mid
        else:
            f_hi = mid

    assert best_f_kpis is not None
    return _finish(
        feasible=True,
        p_tx=best_f_p,
        kpis=best_f_kpis,
        out_pmax=out_pmax_ref,
        reason=reason,
    )
