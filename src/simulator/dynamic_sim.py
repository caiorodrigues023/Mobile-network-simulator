# ---------------------------------------------------------------------------
# dynamic_sim.py — Motor Dinâmico Passo a Passo de Longa Duração (R1, R4, R6, R8)
# ---------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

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
