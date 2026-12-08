# ---------------------------------------------------------------------------
# test_dynamic_physics.py — Validação unitária do Passo 1 (R2, R3 e R9)
# ---------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import j0

from simulator.channel import (
    compute_ar1_coefficients,
    init_dynamic_channel,
    step_dynamic_channel,
)
from simulator.config import SIGMA_R, SIGMA_X
from simulator.mobility import init_mobility_state, step_mobility_state
from simulator.rng import DynamicRngStreams
from simulator.runner import distribute_aps_xy


def _wrap_pi(angle_rad: np.ndarray) -> np.ndarray:
    return (angle_rad + np.pi) % (2.0 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# R9 — Reprodutibilidade e isolamento entre sub-fluxos
# ---------------------------------------------------------------------------


def test_rng_reproducibility_and_stream_isolation():
    ap_xy = distribute_aps_xy(16, 1000.0)
    rho_s, rho_f = compute_ar1_coefficients(50.0 / 3.6, dt_s=0.01, d_corr_m=20.0, carrier_hz=3.5e9)

    def _run(seed: int, burn_other_streams: bool):
        streams = DynamicRngStreams.from_seed(seed)
        if burn_other_streams:
            _ = streams.est_noise.normal(size=5000)
            _ = streams.policy.integers(0, 100, size=5000)
        mob = init_mobility_state(
            K=16,
            ap_xy=ap_xy,
            area_m=1000.0,
            velocity_kmh=50.0,
            dt_s=0.01,
            t_dir_s=0.5,
            rng_init=streams.init,
            rng_mobility=streams.mobility,
        )
        ch = init_dynamic_channel(
            K=16,
            M=16,
            rho_s=rho_s,
            rho_f=rho_f,
            rng_shadowing=streams.shadowing,
            rng_fading=streams.fading,
        )
        for _ in range(200):
            if burn_other_streams:
                _ = streams.est_noise.standard_normal((16, 16))
                _ = streams.policy.random(16)
            step_mobility_state(mob, dt_s=0.01, t_dir_s=0.5, p_turn=0.3, rng_mobility=streams.mobility)
            step_dynamic_channel(ch, rng_shadowing=streams.shadowing, rng_fading=streams.fading)
        return mob.xy.copy(), mob.heading_rad.copy(), ch.z_shad.copy(), ch.h_ray.copy()

    a = _run(seed=12345, burn_other_streams=False)
    b = _run(seed=12345, burn_other_streams=False)
    c = _run(seed=12345, burn_other_streams=True)
    d = _run(seed=54321, burn_other_streams=False)

    for arr_a, arr_b, arr_c in zip(a, b, c):
        assert np.array_equal(arr_a, arr_b)
        assert np.array_equal(arr_a, arr_c)
    assert not np.array_equal(a[0], d[0])
    assert not np.array_equal(a[2], d[2])


def test_channel_disable_flags_return_ones_without_touching_other_streams():
    s_ref = DynamicRngStreams.from_seed(77)
    s_no_shad = DynamicRngStreams.from_seed(77)
    s_no_ray = DynamicRngStreams.from_seed(77)

    ch_ref = init_dynamic_channel(
        8, 9, rho_s=0.95, rho_f=0.5, rng_shadowing=s_ref.shadowing, rng_fading=s_ref.fading
    )
    ch_no_shad = init_dynamic_channel(
        8,
        9,
        rho_s=0.95,
        rho_f=0.5,
        use_shadowing=False,
        rng_shadowing=s_no_shad.shadowing,
        rng_fading=s_no_shad.fading,
    )
    ch_no_ray = init_dynamic_channel(
        8,
        9,
        rho_s=0.95,
        rho_f=0.5,
        use_rayleigh=False,
        rng_shadowing=s_no_ray.shadowing,
        rng_fading=s_no_ray.fading,
    )

    assert np.all(ch_no_shad.shad_lin == 1.0)
    assert np.all(ch_no_shad.z_shad == 0.0)
    assert np.array_equal(ch_no_shad.h_ray, ch_ref.h_ray)

    assert np.all(ch_no_ray.ray_sq == 1.0)
    assert np.all(ch_no_ray.h_ray == 1.0 + 0.0j)
    assert np.array_equal(ch_no_ray.z_shad, ch_ref.z_shad)

    for _ in range(25):
        sl_ref, rq_ref = step_dynamic_channel(ch_ref, s_ref.shadowing, s_ref.fading)
        sl_ns, rq_ns = step_dynamic_channel(ch_no_shad, s_no_shad.shadowing, s_no_shad.fading)
        sl_nr, rq_nr = step_dynamic_channel(ch_no_ray, s_no_ray.shadowing, s_no_ray.fading)
        assert np.all(sl_ns == 1.0)
        assert np.array_equal(rq_ns, rq_ref)
        assert np.all(rq_nr == 1.0)
        assert np.array_equal(sl_nr, sl_ref)

    # Fluxos desativados não devem ter sido consumidos
    fresh = DynamicRngStreams.from_seed(77)
    assert s_no_shad.shadowing.random() == fresh.shadowing.random()
    assert s_no_ray.fading.random() == fresh.fading.random()


# ---------------------------------------------------------------------------
# R2 — Motor de Mobilidade 2D (curvas ±45° e reflexão elástica)
# ---------------------------------------------------------------------------


def test_mobility_long_run_bounds_step_norm_and_turn_rate():
    K = 16
    area_m = 1000.0
    dt_s = 0.01
    t_steps = 30_000
    v_kmh = 120.0
    v_ms = v_kmh / 3.6
    expected_step = v_ms * dt_s
    t_dir_s = 5.0
    p_turn = 0.2
    angle_deg = 45.0
    angle_rad = np.deg2rad(angle_deg)

    streams = DynamicRngStreams.from_seed(2026)
    ap_xy = distribute_aps_xy(16, area_m)
    state = init_mobility_state(
        K=K,
        ap_xy=ap_xy,
        area_m=area_m,
        velocity_kmh=v_kmh,
        dt_s=dt_s,
        t_dir_s=t_dir_s,
        rng_init=streams.init,
        rng_mobility=streams.mobility,
    )

    total_turns = 0
    pos_turns = 0
    neg_turns = 0
    total_bounces = 0
    consec_bounces = np.zeros(K, dtype=int)
    max_consec_bounces = 0

    for _ in range(t_steps):
        prev_xy = state.xy.copy()
        prev_h = state.heading_rad.copy()

        xy, turned, bounced = step_mobility_state(
            state,
            dt_s=dt_s,
            t_dir_s=t_dir_s,
            p_turn=p_turn,
            turn_angle_deg=angle_deg,
            turn_angle_mode="discrete",
            rng_mobility=streams.mobility,
        )

        # 100% dentro de [lo, hi]²
        assert np.all(xy >= state.lo) and np.all(xy <= state.hi)

        # Norma exata v * dt quando não houve reflexão na borda
        no_bounce = ~bounced
        if np.any(no_bounce):
            step_norms = np.hypot(xy[no_bounce, 0] - prev_xy[no_bounce, 0], xy[no_bounce, 1] - prev_xy[no_bounce, 1])
            assert np.allclose(step_norms, expected_step, rtol=1e-10, atol=1e-10)

        # Curvas discretas exatas de ±45° (quando não coincide com bounce no mesmo tick)
        pure_turn = turned & no_bounce
        if np.any(pure_turn):
            dh = _wrap_pi(state.heading_rad[pure_turn] - prev_h[pure_turn])
            assert np.allclose(np.abs(dh), angle_rad, atol=1e-12)
            pos_turns += int(np.sum(dh > 0.0))
            neg_turns += int(np.sum(dh < 0.0))

        total_turns += int(np.sum(turned))
        total_bounces += int(np.sum(bounced))
        consec_bounces = np.where(bounced, consec_bounces + 1, 0)
        cur_max = int(np.max(consec_bounces))
        if cur_max > max_consec_bounces:
            max_consec_bounces = cur_max

    # A 120 km/h em 300 s (10 km por UE), todos cruzam bordas várias vezes sem travar
    assert total_bounces > K * 5
    assert max_consec_bounces <= 2

    # Fração empírica de curvas dentro de p_turn ± 3σ
    n_decisions = (t_steps // int(round(t_dir_s / dt_s))) * K
    emp_p = total_turns / n_decisions
    sigma_p = np.sqrt(p_turn * (1.0 - p_turn) / n_decisions)
    assert abs(emp_p - p_turn) <= 3.0 * sigma_p

    # Balanço ±45° (50% / 50%) dentro de ± 3σ
    n_pure = pos_turns + neg_turns
    assert n_pure > 0
    sigma_sign = np.sqrt(0.25 / n_pure)
    assert abs((pos_turns / n_pure) - 0.5) <= 3.0 * sigma_sign


def test_mobility_continuous_mode_random_interval_and_corner_reflection():
    streams = DynamicRngStreams.from_seed(99)
    ap_xy = distribute_aps_xy(4, 1000.0)

    # Modo contínuo + intervalo sorteado em [3, 7] s
    st = init_mobility_state(
        K=64,
        ap_xy=ap_xy,
        area_m=1000.0,
        velocity_kmh=0.0,  # sem bounce para isolar os ângulos de curva
        dt_s=0.01,
        t_dir_range_s=(3.0, 7.0),
        rng_init=streams.init,
        rng_mobility=streams.mobility,
    )
    assert np.all((st.next_turn_step >= 300) & (st.next_turn_step <= 700))
    assert np.unique(st.next_turn_step).size > 10

    deltas = []
    init_xy = st.xy.copy()
    for _ in range(1500):
        prev_h = st.heading_rad.copy()
        _, turned, bounced = step_mobility_state(
            st,
            dt_s=0.01,
            t_dir_range_s=(3.0, 7.0),
            p_turn=1.0,
            turn_angle_deg=45.0,
            turn_angle_mode="continuous",
            rng_mobility=streams.mobility,
        )
        assert not np.any(bounced)
        if np.any(turned):
            deltas.append(_wrap_pi(st.heading_rad[turned] - prev_h[turned]))

    # Velocidade 0 mantém posições intactas
    assert np.array_equal(st.xy, init_xy)
    all_d = np.concatenate(deltas)
    max_rad = np.deg2rad(45.0)
    assert all_d.size >= 120
    assert np.all(np.abs(all_d) <= max_rad + 1e-12)
    # Contínuo: não fica concentrado apenas em ±45°
    assert np.any(np.abs(all_d) < 0.5 * max_rad)

    # Reflexão simultânea em quina (x > hi e y > hi) + múltiplas reflexões (while)
    corner = init_mobility_state(
        K=2,
        ap_xy=np.zeros((0, 2)),
        area_m=100.0,
        velocity_kmh=np.array([36.0, 3600.0]),  # 10 m/s e 1000 m/s (múltiplos rebatimentos)
        dt_s=0.1,
        margin=10.0,
        init_xy=np.array([[89.5, 89.5], [50.0, 50.0]]),
        init_heading_rad=np.array([np.pi / 4.0, np.pi / 6.0]),
        rng_init=streams.init,
        rng_mobility=streams.mobility,
    )
    xy, _, bounced = step_mobility_state(corner, dt_s=0.1, p_turn=0.0, rng_mobility=streams.mobility)
    assert np.all(bounced)
    assert np.all((xy >= 10.0) & (xy <= 90.0))
    # UE 0 entrou na quina superior direita a +45° → deve sair a -135° (-3π/4)
    assert np.isclose(corner.heading_rad[0], -3.0 * np.pi / 4.0, atol=1e-12)


def test_mobility_empty_k_and_validation():
    empty = init_mobility_state(0, np.zeros((0, 2)), area_m=500.0, velocity_kmh=50.0, dt_s=0.01)
    xy, turned, bounced = step_mobility_state(empty, dt_s=0.01)
    assert xy.shape == (0, 2) and turned.size == 0 and bounced.size == 0

    with pytest.raises(ValueError):
        step_mobility_state(empty, dt_s=0.01, turn_angle_mode="invalid")


# ---------------------------------------------------------------------------
# R3 — Coeficientes AR-1, estacionariedade e autocorrelação
# ---------------------------------------------------------------------------


def test_ar1_coefficients_scalar_vector_v0_and_overrides():
    # v = 0 ⇒ canal congelado (ρ = 1.0 exato)
    rs0, rf0 = compute_ar1_coefficients(0.0, dt_s=0.01, d_corr_m=20.0, carrier_hz=3.5e9)
    assert rs0 == 1.0 and rf0 == 1.0

    streams = DynamicRngStreams.from_seed(11)
    ch = init_dynamic_channel(4, 4, rho_s=rs0, rho_f=rf0, rng_shadowing=streams.shadowing, rng_fading=streams.fading)
    z0, h0 = ch.z_shad.copy(), ch.h_ray.copy()
    for _ in range(10):
        step_dynamic_channel(ch, streams.shadowing, streams.fading)
    assert np.array_equal(ch.z_shad, z0)
    assert np.array_equal(ch.h_ray, h0)

    # 50 km/h, 3.5 GHz, dt = 10 ms ⇒ J_0 < 0 (~ -0.25) quando abs_jakes=False
    v50 = 50.0 / 3.6
    _, rf_signed = compute_ar1_coefficients(v50, dt_s=0.01, carrier_hz=3.5e9, abs_jakes=False)
    _, rf_abs = compute_ar1_coefficients(v50, dt_s=0.01, carrier_hz=3.5e9, abs_jakes=True)
    expected_j0 = float(j0(2.0 * np.pi * (v50 * 3.5e9 / 299_792_458.0) * 0.01))
    assert rf_signed < -0.2
    assert np.isclose(rf_signed, expected_j0, atol=1e-12)
    assert np.isclose(rf_abs, abs(expected_j0), atol=1e-12)

    # Vetor (K,) de velocidades mistas
    vs = np.array([3.0, 50.0, 120.0]) / 3.6
    rs_vec, rf_vec = compute_ar1_coefficients(vs, dt_s=0.01, d_corr_m=20.0, carrier_hz=3.5e9)
    assert rs_vec.shape == (3,) and rf_vec.shape == (3,)
    assert np.allclose(rs_vec, np.exp(-vs * 0.01 / 20.0))

    # Clamp de overrides em [-1.0, 1.0]
    rs_ov, rf_ov = compute_ar1_coefficients(10.0, dt_s=0.01, rho_s_override=1.5, rho_f_override=-1.5)
    assert rs_ov == 1.0 and rf_ov == -1.0


@pytest.mark.parametrize(
    ("v_kmh", "t_steps", "var_tol", "acf_tol"),
    [
        (3.0, 30_000, 0.45, 0.005),  # ρ_s ≈ 0.9996 (alta correlação — agregado em 256 enlaces)
        (120.0, 12_000, 0.25, 0.015),  # ρ_s ≈ 0.9835 (decaimento visível em m = 1..10)
    ],
)
def test_ar1_shadowing_neper_stationarity_and_autocorrelation(v_kmh, t_steps, var_tol, acf_tol):
    K, M = 16, 16  # 256 enlaces em paralelo para baixa variância amostral
    max_lag = 10
    rho_s, _ = compute_ar1_coefficients(v_kmh / 3.6, dt_s=0.01, d_corr_m=20.0)
    streams = DynamicRngStreams.from_seed(300 + int(v_kmh))
    ch = init_dynamic_channel(
        K,
        M,
        rho_s=rho_s,
        sigma_x=SIGMA_X,
        use_shadowing=True,
        use_rayleigh=False,
        rng_shadowing=streams.shadowing,
    )
    assert np.allclose(ch.shad_lin, np.exp(ch.z_shad))

    half = t_steps // 2
    ring = np.empty((max_lag + 1, K, M), dtype=float)
    sum_h = [0.0, 0.0]
    sum2_h = [0.0, 0.0]
    prod = np.zeros(max_lag, dtype=float)
    prod_cnt = np.zeros(max_lag, dtype=float)

    for t in range(t_steps):
        if t > 0:
            step_dynamic_channel(ch, rng_shadowing=streams.shadowing)
        z = ch.z_shad
        slot = t % (max_lag + 1)
        ring[slot] = z

        hi = 0 if t < half else 1
        sum_h[hi] += float(np.sum(z))
        sum2_h[hi] += float(np.sum(z * z))

        lim = min(t, max_lag)
        for m in range(1, lim + 1):
            prev = ring[(t - m) % (max_lag + 1)]
            prod[m - 1] += float(np.sum(z * prev))
            prod_cnt[m - 1] += K * M

    n_half = half * K * M
    mean_1, mean_2 = sum_h[0] / n_half, sum_h[1] / n_half
    var_1 = sum2_h[0] / n_half - mean_1**2
    var_2 = sum2_h[1] / n_half - mean_2**2
    expected_var = SIGMA_X**2  # 4.0 Np²

    assert abs(mean_1) < 0.25 and abs(mean_2) < 0.25
    assert abs(var_1 - expected_var) < var_tol
    assert abs(var_2 - expected_var) < var_tol

    total_n = t_steps * K * M
    total_mean = (sum_h[0] + sum_h[1]) / total_n
    total_var = (sum2_h[0] + sum2_h[1]) / total_n - total_mean**2
    r_hat = (prod / prod_cnt - total_mean**2) / total_var
    lags = np.arange(1, max_lag + 1)
    assert np.allclose(r_hat, rho_s**lags, atol=acf_tol)
    assert np.allclose(ch.shad_lin, np.exp(ch.z_shad))


@pytest.mark.parametrize(
    ("v_kmh", "abs_jakes"),
    [
        (50.0, False),  # J_0 < 0 (~ -0.25): preserva sinal negativo
        (50.0, True),  # |J_0| > 0 (~ +0.25)
        (3.0, False),  # J_0 ≈ +0.91: decaimento suave ρ_f^m
    ],
)
def test_ar1_fast_fading_jakes_stationarity_and_complex_autocorrelation(v_kmh, abs_jakes):
    K, M = 16, 16  # 256 enlaces em paralelo
    t_steps = 8_000
    max_lag = 10
    _, rho_f = compute_ar1_coefficients(
        v_kmh / 3.6, dt_s=0.01, carrier_hz=3.5e9, abs_jakes=abs_jakes
    )
    streams = DynamicRngStreams.from_seed(500 + int(v_kmh) + (1000 if abs_jakes else 0))
    ch = init_dynamic_channel(
        K,
        M,
        rho_f=rho_f,
        sigma_r=SIGMA_R,
        use_shadowing=False,
        use_rayleigh=True,
        rng_fading=streams.fading,
    )
    assert np.allclose(ch.ray_sq, ch.h_ray.real**2 + ch.h_ray.imag**2)

    half = t_steps // 2
    ring = np.empty((max_lag + 1, K, M), dtype=np.complex128)
    pwr_h = [0.0, 0.0]
    prod_re = np.zeros(max_lag, dtype=float)
    prod_cnt = np.zeros(max_lag, dtype=float)

    for t in range(t_steps):
        if t > 0:
            step_dynamic_channel(ch, rng_fading=streams.fading)
        h = ch.h_ray
        slot = t % (max_lag + 1)
        ring[slot] = h

        hi = 0 if t < half else 1
        pwr_h[hi] += float(np.sum(ch.ray_sq))

        lim = min(t, max_lag)
        for m in range(1, lim + 1):
            prev = ring[(t - m) % (max_lag + 1)]
            # Re(h[t] * conj(h[t-m])) = re*re_p + im*im_p (evita alocação complexa)
            prod_re[m - 1] += float(np.sum(h.real * prev.real + h.imag * prev.imag))
            prod_cnt[m - 1] += K * M

    n_half = half * K * M
    ep_1, ep_2 = pwr_h[0] / n_half, pwr_h[1] / n_half
    assert abs(ep_1 - 1.0) < 0.03
    assert abs(ep_2 - 1.0) < 0.03

    mean_pwr = (pwr_h[0] + pwr_h[1]) / (t_steps * K * M)
    r_hat = (prod_re / prod_cnt) / mean_pwr
    lags = np.arange(1, max_lag + 1)

    # Verifica sinal exato de ρ_f no lag 1
    if v_kmh == 50.0 and not abs_jakes:
        assert rho_f < 0.0 and r_hat[0] < 0.0
    else:
        assert rho_f > 0.0 and r_hat[0] > 0.0

    assert np.allclose(r_hat, rho_f**lags, atol=0.015)
    assert np.allclose(ch.ray_sq, ch.h_ray.real**2 + ch.h_ray.imag**2)
