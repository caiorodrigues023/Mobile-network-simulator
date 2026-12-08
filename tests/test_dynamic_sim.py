# ---------------------------------------------------------------------------
# test_dynamic_sim.py — Testes de integração/unitários do Passo 2 (R1, R4, R6, R8)
# ---------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import pytest

from simulator.antennas import smb_gains
from simulator.dynamic_sim import (
    ACTION_COLUMNS,
    EVENT_COLUMNS,
    KPI_COLUMNS,
    compute_instantaneous_ee_bits_j,
    run_dynamic_simulation,
)
from simulator.policies import (
    FixedPowerPolicy,
    MobilityPolicy,
    PolicyCommand,
    PolicyObservation,
    PowerPolicy,
    ReactiveA3Policy,
)
from simulator.schemas import DynamicSimConfig


class _ScheduledDummyPolicy:
    """Política plugável determinística para testar lag, ping-pong, cancelamento e R8/R9."""

    def __init__(
        self,
        ho_schedule: dict[int, tuple[int, int]] | None = None,
        beam_schedule: dict[int, int] | None = None,
    ) -> None:
        self.ho_schedule = ho_schedule or {}
        self.beam_schedule = beam_schedule or {}
        self.K = 0
        self.seen_sinr_t0: np.ndarray | None = None

    def reset(
        self,
        K: int,
        M: int,
        J: int,
        init_ap: np.ndarray,
        init_beam: np.ndarray,
    ) -> None:
        _ = M, J, init_ap, init_beam
        self.K = K

    def step(self, obs: PolicyObservation) -> PolicyCommand:
        if obs.step_idx == 0:
            self.seen_sinr_t0 = obs.sinr_prev_db.copy()
        cmd = PolicyCommand.noop(self.K)
        if obs.step_idx in self.ho_schedule:
            ap_t, b_t = self.ho_schedule[obs.step_idx]
            cmd.ho_triggered[0] = True
            cmd.ho_target_ap[0] = ap_t
            cmd.ho_target_beam[0] = b_t
        if obs.step_idx in self.beam_schedule:
            cmd.beam_triggered[0] = True
            cmd.beam_target[0] = self.beam_schedule[obs.step_idx]
        return cmd


# ---------------------------------------------------------------------------
# Contrato DynamicSimConfig (validação + round-trip JSON)
# ---------------------------------------------------------------------------


def test_dynamic_sim_config_validation_and_json_roundtrip():
    cfg = DynamicSimConfig(
        M=16,
        K=4,
        t_sim_s=60.0,
        warmup_s=5.0,
        mixed_velocities_kmh=(3.0, 30.0, 50.0, 120.0),
        t_dir_range_s=(3.0, 7.0),
        antenna_model="smb",
        L=8,
        J=8,
        abs_jakes=True,
        expert_mode="instant",
        log_raw_rssi=True,
        beam_lag_ms=40.0,
        enable_rlf_ho=True,
    )
    reloaded = DynamicSimConfig.from_json(cfg.to_json())
    assert reloaded == cfg
    assert isinstance(reloaded.mixed_velocities_kmh, tuple)
    assert isinstance(reloaded.t_dir_range_s, tuple)
    assert reloaded.n_steps == 6000
    assert reloaded.warmup_steps == 500
    assert reloaded.j_eff == 8

    with pytest.raises(ValueError):
        DynamicSimConfig(t_sim_s=5.0, warmup_s=5.0)
    with pytest.raises(ValueError):
        DynamicSimConfig(l3_alpha=0.0)
    with pytest.raises(ValueError):
        DynamicSimConfig(rho_f_override=-1.5)
    with pytest.raises(ValueError):
        DynamicSimConfig(K=4, mixed_velocities_kmh=(3.0, 50.0))

    cfg_dpc = DynamicSimConfig(M=4, K=2, t_sim_s=0.1, warmup_s=0.0, power_mode="dpc_fixed")
    with pytest.raises(NotImplementedError):
        run_dynamic_simulation(cfg_dpc)


# ---------------------------------------------------------------------------
# 1. Orientação de G_eff (crítico: linhas = RX, colunas = TX)
# ---------------------------------------------------------------------------


def test_geff_orientation_asymmetric_two_ues():
    """
    2 APs e 2 UEs fortemente assimétricos:
      - AP 0 em (100, 500), AP 1 em (200, 500)
      - UE 0 em (110, 500) conectado ao AP 0 → d(0→AP0)=10 m, d(0→AP1)=90 m
      - UE 1 em (160, 500) conectado ao AP 1 → d(1→AP1)=40 m, d(1→AP0)=60 m
    Se G_eff estivesse transposta, UE 0 receberia interferência de 90 m (errado!)
    e UE 1 de 60 m (errado!), mudando a SINR em ~7 dB.
    """
    ap_xy = np.array([[100.0, 500.0], [200.0, 500.0]])
    ue_xy = np.array([[110.0, 500.0], [160.0, 500.0]])
    k_c = 1e-4
    n_exp = 4.0
    p_w = 1.0  # 30 dBm
    p_n = 100e6 * 1e-20  # 1e-12 W

    # Caso A: Omni
    cfg_omni = DynamicSimConfig(
        M=2,
        K=2,
        area_m=1000.0,
        dt_s=0.01,
        t_sim_s=0.01,
        warmup_s=0.0,
        velocity_kmh=0.0,
        use_shadowing=False,
        use_rayleigh=False,
        antenna_model="omni",
        p_fixed_dbm=30.0,
        hysteresis_db=50.0,
    )
    res_o = run_dynamic_simulation(
        cfg_omni,
        ap_xy=ap_xy,
        init_xy=ue_xy,
        init_heading_rad=np.zeros(2),
        init_serving_ap=np.array([0, 1]),
    )
    assert res_o.kpis is not None

    # Fórmula fechada à mão (uplink: interferência em AP k vem do TX i != k)
    g00 = k_c / (10.0**n_exp)  # TX 0 -> AP 0 (RX 0)
    g01 = k_c / (60.0**n_exp)  # TX 1 -> AP 0 (RX 0)
    g11 = k_c / (40.0**n_exp)  # TX 1 -> AP 1 (RX 1)
    g10 = k_c / (90.0**n_exp)  # TX 0 -> AP 1 (RX 1)

    sinr0_db_true = 10.0 * np.log10((p_w * g00) / (p_w * g01 + p_n))
    sinr1_db_true = 10.0 * np.log10((p_w * g11) / (p_w * g10 + p_n))
    sinr0_db_wrong_T = 10.0 * np.log10((p_w * g00) / (p_w * g10 + p_n))

    got_sinr = res_o.kpis[0, :, 5]
    assert np.isclose(got_sinr[0], sinr0_db_true, atol=1e-4)
    assert np.isclose(got_sinr[1], sinr1_db_true, atol=1e-4)
    assert abs(got_sinr[0] - sinr0_db_wrong_T) > 5.0

    # Caso B: SMB (L=8, J=8) com ganhos direcionais assimétricos nos feixes
    ue_xy_smb = np.array([[120.0, 515.0], [185.0, 470.0]])
    serv_ap = np.array([0, 1])
    serv_beam = np.array([1, 6])
    cfg_smb = DynamicSimConfig(
        M=2,
        K=2,
        area_m=1000.0,
        dt_s=0.01,
        t_sim_s=0.01,
        warmup_s=0.0,
        velocity_kmh=0.0,
        use_shadowing=False,
        use_rayleigh=False,
        antenna_model="smb",
        L=8,
        J=8,
        p_fixed_dbm=30.0,
        hysteresis_db=50.0,
        beam_hysteresis_db=50.0,
    )
    res_s = run_dynamic_simulation(
        cfg_smb,
        ap_xy=ap_xy,
        init_xy=ue_xy_smb,
        init_heading_rad=np.zeros(2),
        init_serving_ap=serv_ap,
        init_serving_beam=serv_beam,
    )
    assert res_s.kpis is not None

    dx = ue_xy_smb[:, None, 0] - ap_xy[None, :, 0]
    dy = ue_xy_smb[:, None, 1] - ap_xy[None, :, 1]
    d_mat = np.hypot(dx, dy)
    phi_mat = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
    G_mat = smb_gains(phi_mat, L=8, J=8)
    g_full = (k_c / (d_mat**n_exp))[:, :, None] * G_mat

    u0 = g_full[0, 0, 1]
    i0 = g_full[1, 0, 1]  # TX 1 visto pelo AP 0 / feixe 1 (RX 0)
    u1 = g_full[1, 1, 6]
    i1 = g_full[0, 1, 6]  # TX 0 visto pelo AP 1 / feixe 6 (RX 1)
    assert np.isclose(res_s.kpis[0, 0, 5], 10.0 * np.log10(u0 / (i0 + p_n)), atol=1e-4)
    assert np.isclose(res_s.kpis[0, 1, 5], 10.0 * np.log10(u1 / (i1 + p_n)), atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Lag explícito (ΔT > 0 e ΔT == 0 sem atraso oculto de 1 tick)
# ---------------------------------------------------------------------------


def test_explicit_ho_lag_positive_and_zero():
    ap_xy = np.array([[200.0, 500.0], [800.0, 500.0]])
    init_xy = np.array([[470.0, 500.0]])  # aproxima-se da fronteira em x = 500 m
    base_kw = dict(
        M=2,
        K=1,
        area_m=1000.0,
        dt_s=0.01,
        t_sim_s=3.0,
        warmup_s=0.0,
        velocity_kmh=144.0,  # 40 m/s → 0.4 m/tick (cruza x=500 e atinge H=3 dB rapidamente)
        p_turn=0.0,
        use_shadowing=False,
        use_rayleigh=False,
        l3_alpha=1.0,
        hysteresis_db=3.0,
        ttt_ms=50.0,  # 5 ticks
    )

    # ΔT = 60 ms (6 ticks)
    res_lag = run_dynamic_simulation(
        DynamicSimConfig(ho_lag_ms=60.0, **base_kw),
        ap_xy=ap_xy,
        init_xy=init_xy,
        init_heading_rad=np.array([0.0]),
        init_serving_ap=np.array([0]),
    )
    assert res_lag.events is not None and res_lag.states_idx is not None and res_lag.actions is not None
    trig_ticks = np.flatnonzero(res_lag.events[:, 0, 1])
    comp_ticks = np.flatnonzero(res_lag.events[:, 0, 2])
    assert trig_ticks.size == 1 and comp_ticks.size == 1
    t_trig, t_comp = int(trig_ticks[0]), int(comp_ticks[0])
    assert t_comp - t_trig == 6
    # Permanece no AP antigo durante [t_trig, t_trig + 5] com pending_ho_flag == 1
    assert np.all(res_lag.states_idx[t_trig:t_comp, 0, 0] == 0)
    assert np.all(res_lag.actions[t_trig:t_comp, 0, 3] == 1)
    # Efetivado exatamente em t_comp
    assert res_lag.states_idx[t_comp, 0, 0] == 1
    assert res_lag.actions[t_comp, 0, 3] == 0

    # ΔT = 0 ms (0 ticks — efetiva no PRÓPRIO tick t_trig, sem atraso oculto de 1 passo)
    res_zero = run_dynamic_simulation(
        DynamicSimConfig(ho_lag_ms=0.0, **base_kw),
        ap_xy=ap_xy,
        init_xy=init_xy,
        init_heading_rad=np.array([0.0]),
        init_serving_ap=np.array([0]),
    )
    assert res_zero.events is not None and res_zero.states_idx is not None and res_zero.kpis is not None
    assert res_zero.actions is not None
    trig0 = np.flatnonzero(res_zero.events[:, 0, 1])
    comp0 = np.flatnonzero(res_zero.events[:, 0, 2])
    assert trig0.size == 1 and comp0.size == 1
    assert int(trig0[0]) == t_trig
    assert int(comp0[0]) == t_trig
    assert res_zero.states_idx[t_trig - 1, 0, 0] == 0
    assert res_zero.states_idx[t_trig, 0, 0] == 1
    assert res_zero.actions[t_trig, 0, 3] == 0
    # A SINR em t_trig já deve refletir o AP 1 (maior que a do AP 0 com lag)
    assert res_zero.kpis[t_trig, 0, 5] > res_lag.kpis[t_trig, 0, 5] + 2.5


# ---------------------------------------------------------------------------
# 3. Histerese, TTT, troca de candidato, bloqueio pending_ho e filtro L3
# ---------------------------------------------------------------------------


def test_hysteresis_ttt_candidate_switch_and_pending_block():
    pol = ReactiveA3Policy(hysteresis_db=3.0, ttt_steps=4, beam_hysteresis_db=1.0)
    pol.reset(K=1, M=3, J=2, init_ap=np.array([0]), init_beam=np.array([0]))

    def _obs(step: int, rssi: list[list[float]], pending_ho: bool = False) -> PolicyObservation:
        arr = np.array([rssi], dtype=float)  # (1, 3, 2)
        return PolicyObservation(
            step_idx=step,
            t_s=step * 0.01,
            serving_ap=np.array([0]),
            serving_beam=np.array([0]),
            rssi_inst_dbm=arr,
            rssi_l3_dbm=arr,
            pending_ho=np.array([pending_ho]),
            pending_beam=np.array([False]),
            sinr_prev_db=np.array([10.0]),
            p_tx_dbm=np.array([30.0]),
        )

    # Pico isolado de 3 ticks (< ttt=4) para AP 1, seguido de queda → zera e NÃO dispara
    for s in range(3):
        cmd = pol.step(_obs(s, [[-80, -82], [-75, -80], [-85, -85]]))
        assert not cmd.ho_triggered[0]
    assert pol.ttt_counter[0] == 3
    # Margem de exatamente 3.0 dB não satisfaz '>' estrito → zera
    cmd = pol.step(_obs(3, [[-80, -82], [-77, -80], [-85, -85]]))
    assert not cmd.ho_triggered[0] and pol.ttt_counter[0] == 0 and pol.cand_ap[0] == -1

    # 2 ticks com AP 1, depois troca candidato para AP 2 → reinicia contador em 1
    pol.step(_obs(4, [[-80, -82], [-75, -80], [-85, -85]]))
    pol.step(_obs(5, [[-80, -82], [-75, -80], [-85, -85]]))
    assert pol.cand_ap[0] == 1 and pol.ttt_counter[0] == 2
    cmd = pol.step(_obs(6, [[-80, -82], [-75, -80], [-70, -72]]))
    assert not cmd.ho_triggered[0] and pol.cand_ap[0] == 2 and pol.ttt_counter[0] == 1

    # pending_ho=True bloqueia tanto HO quanto beam_switch intra-AP e zera TTT
    cmd_blk = pol.step(_obs(7, [[-80, -60], [-75, -80], [-65, -72]], pending_ho=True))
    assert not cmd_blk.ho_triggered[0]
    assert not cmd_blk.beam_triggered[0]
    assert pol.ttt_counter[0] == 0

    # Agora 4 ticks consecutivos para AP 2 (melhor feixe = 1) → dispara no 4º
    for s in range(8, 11):
        cmd = pol.step(_obs(s, [[-80, -82], [-75, -80], [-72, -68]]))
        assert not cmd.ho_triggered[0]
    cmd_fire = pol.step(_obs(11, [[-80, -82], [-75, -80], [-72, -68]]))
    assert cmd_fire.ho_triggered[0]
    assert cmd_fire.ho_target_ap[0] == 2 and cmd_fire.ho_target_beam[0] == 1
    assert not cmd_fire.beam_triggered[0]
    assert pol.ttt_counter[0] == 0


def test_l3_filter_alpha_one_and_smoothing():
    cfg_raw = DynamicSimConfig(
        M=4,
        K=2,
        dt_s=0.01,
        t_sim_s=0.2,
        warmup_s=0.0,
        est_noise_std_db=3.0,
        l3_alpha=1.0,
        log_raw_rssi=True,
        hysteresis_db=50.0,
    )
    res_raw = run_dynamic_simulation(cfg_raw)
    assert res_raw.states_serv_rssi is not None
    assert res_raw.states_rssi_ap is not None
    assert res_raw.states_rssi_ap_raw is not None
    assert np.allclose(res_raw.states_serv_rssi[:, :, 0], res_raw.states_serv_rssi[:, :, 1], atol=1e-6)
    assert np.allclose(res_raw.states_rssi_ap, res_raw.states_rssi_ap_raw, atol=1e-6)

    alpha = 0.2
    cfg_l3 = DynamicSimConfig(
        M=4,
        K=2,
        dt_s=0.01,
        t_sim_s=0.2,
        warmup_s=0.0,
        est_noise_std_db=3.0,
        l3_alpha=alpha,
        hysteresis_db=50.0,
    )
    res_l3 = run_dynamic_simulation(cfg_l3)
    assert res_l3.states_serv_rssi is not None
    inst = res_l3.states_serv_rssi[:, 0, 0]
    l3 = res_l3.states_serv_rssi[:, 0, 1]
    assert np.isclose(l3[0], inst[0], atol=1e-5)
    assert np.isclose(l3[1], (1.0 - alpha) * l3[0] + alpha * inst[1], atol=1e-4)
    assert np.std(np.diff(l3)) < np.std(np.diff(inst))


# ---------------------------------------------------------------------------
# 4. Beam Switching intra-AP (SMB) e cancelamento por HO
# ---------------------------------------------------------------------------


def test_smb_beam_switching_and_ho_cancels_pending_beam():
    # 1 AP em (500, 500), 1 UE passando tangencialmente a y = 520 m → cruza vários feixes SMB
    ap1 = np.array([[500.0, 500.0]])
    cfg_b = DynamicSimConfig(
        M=1,
        K=1,
        area_m=1000.0,
        dt_s=0.01,
        t_sim_s=1.0,
        warmup_s=0.0,
        velocity_kmh=216.0,  # 60 m/s → cruza de x=470 a x=530
        p_turn=0.0,
        use_shadowing=False,
        use_rayleigh=False,
        antenna_model="smb",
        L=8,
        J=8,
        l3_alpha=1.0,
        beam_hysteresis_db=1.0,
        beam_lag_ms=20.0,
    )
    res_b = run_dynamic_simulation(
        cfg_b,
        ap_xy=ap1,
        init_xy=np.array([[470.0, 520.0]]),
        init_heading_rad=np.array([0.0]),
    )
    assert EVENT_COLUMNS == (
        "outage",
        "ho_triggered",
        "ho_completed",
        "beam_triggered",
        "beam_switch",
        "ping_pong",
        "rlf_triggered",
    )
    assert res_b.events is not None and res_b.states_idx is not None
    assert np.all(res_b.states_idx[:, 0, 0] == 0)
    assert int(np.sum(res_b.events[:, 0, 2])) == 0  # nenhum HO
    assert int(np.sum(res_b.events[:, 0, 3])) >= 2  # disparos de beam switch intra-AP
    assert int(np.sum(res_b.events[:, 0, 4])) >= 2  # trocas de feixe concluídas intra-AP
    assert res_b.summary_kpis["beam_triggered_total"] == int(np.sum(res_b.events[:, 0, 3]))
    assert res_b.summary_kpis["beam_switch_total"] == int(np.sum(res_b.events[:, 0, 4]))
    assert res_b.states_rssi_serv_beams is not None and res_b.states_rssi_serv_beams.shape == (100, 1, 8)

    # HO cancela beam_switch pendente do AP antigo
    dummy = _ScheduledDummyPolicy(
        beam_schedule={2: 3},  # agendado para t = 2 + 6 = 8
        ho_schedule={4: (1, 5)},  # dispara em t = 4 → cancela beam 3, efetiva AP 1 / feixe 5 em t = 7
    )
    cfg_cancel = DynamicSimConfig(
        M=2,
        K=1,
        area_m=1000.0,
        dt_s=0.01,
        t_sim_s=0.15,
        warmup_s=0.0,
        velocity_kmh=0.0,
        use_shadowing=False,
        use_rayleigh=False,
        antenna_model="smb",
        L=8,
        J=8,
        ho_lag_ms=30.0,
        beam_lag_ms=60.0,
    )
    res_c = run_dynamic_simulation(
        cfg_cancel,
        mobility_policy=dummy,
        ap_xy=np.array([[200.0, 500.0], [800.0, 500.0]]),
        init_xy=np.array([[500.0, 500.0]]),
        init_heading_rad=np.array([0.0]),
        init_serving_ap=np.array([0]),
        init_serving_beam=np.array([0]),
    )
    assert res_c.events is not None and res_c.states_idx is not None
    assert int(np.sum(res_c.events[:, 0, 3])) == 1  # beam switch foi disparado em t = 2
    assert res_c.events[2, 0, 3] == 1
    assert int(np.sum(res_c.events[:, 0, 4])) == 0  # beam switch antigo cancelado pelo HO!
    assert int(np.sum(res_c.events[:, 0, 2])) == 1
    assert res_c.events[7, 0, 2] == 1
    assert res_c.states_idx[7, 0, 0] == 1 and res_c.states_idx[7, 0, 1] == 5
    # Em t = 8 (quando o beam 3 antigo venceria), feixe permanece 5 no AP 1
    assert res_c.states_idx[8, 0, 0] == 1 and res_c.states_idx[8, 0, 1] == 5
    # Contabilidade separada: disparados (1 HO + 1 beam = 2) vs. concluídos (1 HO + 0 beam = 1)
    assert res_c.summary_kpis["ho_triggered_total"] == 1
    assert res_c.summary_kpis["ho_completed_total"] == 1
    assert res_c.summary_kpis["beam_triggered_total"] == 1
    assert res_c.summary_kpis["beam_switch_total"] == 0
    assert res_c.summary_kpis["signaling_triggered_total"] == 2
    assert res_c.summary_kpis["signaling_completed_total"] == 1
    assert "signaling_events_total" not in res_c.summary_kpis


# ---------------------------------------------------------------------------
# 5. Ping-pong, Outage e RLF opcional (nunca em t = 0)
# ---------------------------------------------------------------------------


def test_ping_pong_outage_and_optional_rlf():
    # Ping-pong: janela = 0.50 s (50 ticks), lag = 0
    # t=10: 0->1 (1º HO, não é PP)
    # t=40: 1->0 (30 < 50 ticks → PING-PONG!)
    # t=110: 0->1 (70 >= 50 ticks → NÃO é ping-pong)
    pol_pp = _ScheduledDummyPolicy(ho_schedule={10: (1, 0), 40: (0, 0), 110: (1, 0)})
    cfg_pp = DynamicSimConfig(
        M=2,
        K=1,
        area_m=1000.0,
        dt_s=0.01,
        t_sim_s=1.3,
        warmup_s=0.0,
        velocity_kmh=0.0,
        use_shadowing=False,
        use_rayleigh=False,
        ho_lag_ms=0.0,
        ping_pong_window_s=0.5,
    )
    res_pp = run_dynamic_simulation(
        cfg_pp,
        mobility_policy=pol_pp,
        ap_xy=np.array([[200.0, 500.0], [800.0, 500.0]]),
        init_xy=np.array([[500.0, 500.0]]),
        init_heading_rad=np.array([0.0]),
        init_serving_ap=np.array([0]),
    )
    assert res_pp.events is not None
    assert pol_pp.seen_sinr_t0 is not None and np.all(np.isposinf(pol_pp.seen_sinr_t0))
    assert res_pp.events[10, 0, 5] == 0
    assert res_pp.events[40, 0, 5] == 1
    assert res_pp.events[110, 0, 5] == 0
    assert res_pp.summary_kpis["ping_pong_total"] == 1
    assert res_pp.summary_kpis["ho_completed_total"] == 3

    # Outage flag bate exatamente com sinr_db < outage_sinr_db em cenário com fading/interferência
    cfg_out = DynamicSimConfig(M=4, K=8, dt_s=0.01, t_sim_s=0.5, warmup_s=0.1, seed=7)
    res_out = run_dynamic_simulation(cfg_out)
    assert res_out.events is not None and res_out.kpis is not None
    expected_out = (res_out.kpis[:, :, 5] < cfg_out.outage_sinr_db).astype(np.uint8)
    assert np.array_equal(res_out.events[:, :, 0], expected_out)

    # RLF opcional: UE longe do AP 0 (em outage desde t = 0) e perto do AP 1, com histerese=50 dB
    # rlf_window_ms = 50 ms (5 ticks): t=0 tem sinr_prev=+inf (não conta), t=1..5 contam → dispara em t=5
    cfg_rlf = DynamicSimConfig(
        M=2,
        K=1,
        area_m=1000.0,
        dt_s=0.01,
        t_sim_s=0.2,
        warmup_s=0.0,
        velocity_kmh=0.0,
        use_shadowing=False,
        use_rayleigh=False,
        hysteresis_db=50.0,
        ho_lag_ms=20.0,
        enable_rlf_ho=True,
        rlf_window_ms=50.0,
        p_fixed_dbm=20.0,
    )
    res_rlf = run_dynamic_simulation(
        cfg_rlf,
        ap_xy=np.array([[100.0, 500.0], [900.0, 500.0]]),
        init_xy=np.array([[880.0, 500.0]]),  # 780 m do AP 0 (outage severo), 20 m do AP 1
        init_heading_rad=np.array([0.0]),
        init_serving_ap=np.array([0]),
    )
    assert res_rlf.events is not None and res_rlf.states_idx is not None
    assert res_rlf.events[0, 0, 6] == 0  # NUNCA dispara RLF em t = 0!
    assert np.all(res_rlf.events[:5, 0, 6] == 0)
    assert res_rlf.events[5, 0, 6] == 1 and res_rlf.events[5, 0, 1] == 1
    assert res_rlf.events[7, 0, 2] == 1 and res_rlf.states_idx[7, 0, 0] == 1
    assert res_rlf.events[7, 0, 0] == 0  # saiu de outage após completar o RLF handover


# ---------------------------------------------------------------------------
# 6. expert_mode, interface plugável (R8), isolamento (R9), save_logs e warm-up
# ---------------------------------------------------------------------------


def test_expert_modes_pluggable_policy_r9_isolation_and_save_logs():
    assert isinstance(ReactiveA3Policy(), MobilityPolicy)
    assert isinstance(FixedPowerPolicy(), PowerPolicy)

    common = dict(
        M=9,
        K=8,
        dt_s=0.01,
        t_sim_s=0.6,
        warmup_s=0.2,
        seed=314,
        velocity_kmh=50.0,
        use_shadowing=True,
        use_rayleigh=True,
        ho_lag_ms=40.0,
    )
    res_ls = run_dynamic_simulation(DynamicSimConfig(expert_mode="large_scale", **common))
    res_in = run_dynamic_simulation(DynamicSimConfig(expert_mode="instant", **common))

    assert res_ls.actions is not None and res_in.actions is not None
    assert res_ls.kpis is not None and res_ls.events is not None
    assert res_ls.kpis.shape == (60, 8, len(KPI_COLUMNS))
    assert res_ls.actions.shape == (60, 8, len(ACTION_COLUMNS))
    assert res_ls.events.shape == (60, 8, len(EVENT_COLUMNS))
    # Modos de expert diferem quando há Rayleigh ativo
    assert not np.array_equal(res_ls.actions[:, :, 4], res_in.actions[:, :, 4])

    # Política plugável dummy sofre o mesmo lag ΔT e NÃO altera física (xy, z_shad, h_ray)
    dummy = _ScheduledDummyPolicy(ho_schedule={5: (1 if res_ls.states_idx[0, 0, 0] == 0 else 0, 0)})
    assert isinstance(dummy, MobilityPolicy)
    res_dum = run_dynamic_simulation(DynamicSimConfig(**common), mobility_policy=dummy)
    assert res_dum.events is not None
    assert res_dum.events[5, 0, 1] == 1
    assert res_dum.events[9, 0, 2] == 1  # lag = 4 ticks (40 ms)

    assert np.array_equal(res_dum.final_xy, res_ls.final_xy)
    assert np.array_equal(res_dum.final_heading_rad, res_ls.final_heading_rad)
    assert np.array_equal(res_dum.final_z_shad, res_ls.final_z_shad)
    assert np.array_equal(res_dum.final_h_ray, res_ls.final_h_ray)

    # save_logs=False não aloca tensores e mantém summary_kpis idêntico
    res_nolog = run_dynamic_simulation(DynamicSimConfig(save_logs=False, **common))
    assert res_nolog.t_s is None and res_nolog.kpis is None and res_nolog.states_rssi_ap is None
    assert res_nolog.actions is None and res_nolog.events is None
    for key in (
        "eval_steps",
        "outage_rate_pct",
        "mean_sinr_db",
        "mean_se_bps_hz",
        "energy_efficiency_bits_j",
        "energy_efficiency_mbit_j",
        "ho_triggered_total",
        "ho_completed_total",
        "beam_triggered_total",
        "beam_switch_total",
        "signaling_triggered_total",
        "signaling_completed_total",
        "ping_pong_total",
    ):
        assert np.isclose(res_nolog.summary_kpis[key], res_ls.summary_kpis[key], rtol=1e-12, atol=1e-12)

    assert np.isclose(
        res_ls.summary_kpis["energy_efficiency_bits_j"],
        res_ls.summary_kpis["energy_efficiency_mbit_j"] * 1e6,
        rtol=1e-12,
    )
    assert res_ls.summary_kpis["p10_ee_bits_j"] is not None
    assert res_ls.summary_kpis["p50_ee_bits_j"] is not None
    assert 0.0 <= res_ls.summary_kpis["p10_ee_bits_j"] <= res_ls.summary_kpis["p50_ee_bits_j"]
    assert res_nolog.summary_kpis["p10_ee_bits_j"] is None
    assert res_nolog.summary_kpis["p50_ee_bits_j"] is None

    # Proteção EE quando p_tx_w <= 0 / p_tx_dbm não finito (UE bloqueado no Dual-Loop)
    se_arr = np.array([2.0, 3.0, 4.0, 0.0, np.nan])
    p_dbm_arr = np.array([30.0, -np.inf, -5000.0, np.nan, 30.0])
    ee_arr = compute_instantaneous_ee_bits_j(se_arr, p_dbm_arr, b_total_hz=100e6)
    assert np.all(np.isfinite(ee_arr))
    assert np.isclose(ee_arr[0], 200e6, rtol=1e-12)
    assert np.all(ee_arr[1:] == 0.0)

    ee_zero_w = compute_instantaneous_ee_bits_j(
        np.array([5.0, 5.0]), np.array([30.0, 30.0]), b_total_hz=100e6, p_tx_w=np.array([0.0, -1.0])
    )
    assert np.array_equal(ee_zero_w, np.array([0.0, 0.0]))

    class _ZeroPowerPolicy:
        def reset(self, K: int, p_init_dbm: np.ndarray) -> None:
            self._p = np.full(K, -np.inf, dtype=float)
            self._step = np.zeros(K, dtype=np.int16)

        def step(self, sinr_lin: np.ndarray, active: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            _ = sinr_lin, active
            return self._p.copy(), self._step.copy()

    cfg_zero_p = DynamicSimConfig(M=4, K=2, dt_s=0.01, t_sim_s=0.05, warmup_s=0.01, seed=1)
    res_zp = run_dynamic_simulation(cfg_zero_p, power_policy=_ZeroPowerPolicy())
    assert res_zp.summary_kpis["energy_efficiency_bits_j"] == 0.0
    assert res_zp.summary_kpis["energy_efficiency_mbit_j"] == 0.0
    assert res_zp.summary_kpis["p10_ee_bits_j"] == 0.0
    assert res_zp.summary_kpis["p50_ee_bits_j"] == 0.0
    assert res_zp.summary_kpis["outage_rate_pct"] == 100.0

    # warm-up exclui os primeiros 20 ticks (0.2 s) de summary_kpis, preservando todos os 60 no log
    assert res_ls.summary_kpis["warmup_steps"] == 20
    assert res_ls.summary_kpis["eval_steps"] == 40
    assert res_ls.t_s is not None and res_ls.t_s.shape == (60,)
    manual_out_pct = float(np.mean(res_ls.events[20:, :, 0]) * 100.0)
    assert np.isclose(res_ls.summary_kpis["outage_rate_pct"], manual_out_pct, atol=1e-12)
