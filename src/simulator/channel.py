# ---------------------------------------------------------------------------
# channel.py — Modelagem de propagação vetorizada: Geometria, Path Loss,
#              Shadowing log-normal e Fast Fading (Rayleigh)
# ---------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import j0

from .config import D_0, K_CONST, PATHLOSS_EXP, SIGMA_R, SIGMA_X
from .schemas import ChannelConfig

_SPEED_OF_LIGHT_MPS: float = 299_792_458.0


def _to_coords(arr) -> np.ndarray:
    """Converte lista de objetos (UE, AP) ou array de coordenadas para matriz (N, 2)."""
    if len(arr) == 0:
        return np.zeros((0, 2), dtype=float)
    if hasattr(arr[0], "x") and hasattr(arr[0], "y"):
        return np.array([[obj.x, obj.y] for obj in arr], dtype=float)
    arr_np = np.asarray(arr, dtype=float)
    if arr_np.ndim == 1:
        return arr_np.reshape(-1, 2)
    return arr_np


# ---------------------------------------------------------------------------
# Geometria espacial e angular
# ---------------------------------------------------------------------------


def distance_matrix(ue_xy, ap_xy, d_0: float = D_0) -> np.ndarray:
    """Retorna matriz (K, M) de distâncias Euclidianas com piso d_0."""
    ue_coords = _to_coords(ue_xy)
    ap_coords = _to_coords(ap_xy)
    dx = ue_coords[:, None, 0] - ap_coords[None, :, 0]
    dy = ue_coords[:, None, 1] - ap_coords[None, :, 1]
    return np.maximum(np.hypot(dx, dy), d_0)


def angle_matrix(ue_xy, ap_xy) -> np.ndarray:
    """
    Calcula matriz (K, M) de ângulos de azimute em [0, 2π) de cada UE em relação a cada AP.
    Aceita matrizes (N, 2) ou listas legadas de objetos UE/AP.
    """
    ue_coords = _to_coords(ue_xy)
    ap_coords = _to_coords(ap_xy)
    dx = ue_coords[:, None, 0] - ap_coords[None, :, 0]
    dy = ue_coords[:, None, 1] - ap_coords[None, :, 1]
    return np.mod(np.arctan2(dy, dx), 2.0 * np.pi)


# ---------------------------------------------------------------------------
# Shadowing log-normal e Fast Fading (Rayleigh)
# ---------------------------------------------------------------------------


def gerar_shadowing(
    K,
    M,
    sigma_x: float = SIGMA_X,
    use_shadowing: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sorteia shadowing log-normal exp(N(0, sigma_x)) independente por link (K, M).
    Se use_shadowing=False ou sigma_x <= 0, retorna matriz de 1.0.
    """
    n_k = len(K) if hasattr(K, "__len__") else int(K)
    n_m = len(M) if hasattr(M, "__len__") else int(M)
    if not use_shadowing or sigma_x <= 0.0:
        return np.ones((n_k, n_m), dtype=float)
    if rng is not None:
        return rng.lognormal(0.0, sigma_x, size=(n_k, n_m))
    return np.random.lognormal(0.0, sigma_x, size=(n_k, n_m))


def gerar_rayleigh(
    K,
    M,
    sigma_r: float = SIGMA_R,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sorteia amplitude de fading Rayleigh sqrt(X1² + X2²) independente por link (K, M).
    Com sigma_r = 1/sqrt(2), E[r²] = 1.0 (potência média unitária).
    """
    n_k = len(K) if hasattr(K, "__len__") else int(K)
    n_m = len(M) if hasattr(M, "__len__") else int(M)
    if rng is not None:
        x1 = rng.normal(0.0, sigma_r, size=(n_k, n_m))
        x2 = rng.normal(0.0, sigma_r, size=(n_k, n_m))
    else:
        x1 = np.random.normal(0.0, sigma_r, size=(n_k, n_m))
        x2 = np.random.normal(0.0, sigma_r, size=(n_k, n_m))
    return np.hypot(x1, x2)


# ---------------------------------------------------------------------------
# Matriz de ganho de canal (K, M, B)
# ---------------------------------------------------------------------------


def gain_matrix(
    ue_xy,
    ap_xy,
    G: np.ndarray,
    shadowing: Optional[np.ndarray] = None,
    use_rayleigh: bool = False,
    use_shadowing: bool = True,
    rayleigh: Optional[np.ndarray] = None,
    pathloss_exp: float = PATHLOSS_EXP,
    k_const: float = K_CONST,
    d_0: float = D_0,
    sigma_x: float = SIGMA_X,
    sigma_r: float = SIGMA_R,
    channel_cfg: Optional[ChannelConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Calcula a matriz de ganho de canal (K, M, B):
        g[k, m, b] = shadowing[k, m] * rayleigh[k, m]² * (k_const / d[k, m]^n) * G[k, m, b]

    Aceita `channel_cfg: ChannelConfig` ou parâmetros individuais.
    Permite passar `shadowing` e `rayleigh` pré-sorteados para garantir comparação
    justa sob realizações de canal idênticas entre modelos/algoritmos.
    """
    if channel_cfg is not None:
        use_shadowing = channel_cfg.use_shadowing
        sigma_x = channel_cfg.sigma_x
        use_rayleigh = channel_cfg.use_rayleigh
        sigma_r = channel_cfg.sigma_r
        pathloss_exp = channel_cfg.pathloss_exp
        k_const = channel_cfg.k_const
        d_0 = channel_cfg.d_0

    ue_coords = _to_coords(ue_xy)
    ap_coords = _to_coords(ap_xy)
    K, M = ue_coords.shape[0], ap_coords.shape[0]

    if shadowing is None:
        shadowing_arr = gerar_shadowing(
            K, M, sigma_x=sigma_x, use_shadowing=use_shadowing, rng=rng
        )
    else:
        shadowing_arr = np.asarray(shadowing, dtype=float)
    if shadowing_arr.ndim == 2:
        shadowing_arr = shadowing_arr[:, :, None]

    if rayleigh is not None:
        rayleigh_sq = np.asarray(rayleigh, dtype=float) ** 2
        if rayleigh_sq.ndim == 2:
            rayleigh_sq = rayleigh_sq[:, :, None]
    elif use_rayleigh:
        rayleigh_sq = gerar_rayleigh(K, M, sigma_r=sigma_r, rng=rng)[:, :, None] ** 2
    else:
        rayleigh_sq = 1.0

    d = distance_matrix(ue_coords, ap_coords, d_0=d_0)
    return shadowing_arr * rayleigh_sq * (k_const / (d[:, :, None] ** pathloss_exp)) * G


# ---------------------------------------------------------------------------
# Beamforming adaptativo (MRC UCA & ULA) — vetorizado + wrapper legado
# ---------------------------------------------------------------------------


def adaptive_gains_vec(
    phi: np.ndarray,
    serving_ap: np.ndarray,
    L: int = 8,
    aoa_err_deg: float = 0.0,
    array_type: str = "uca",
    rng: Optional[np.random.Generator] = None,
    aoa_noise_rad: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula de forma 100% vetorizada a matriz de ganhos espaciais Gm (K, K)
    e os ângulos efetivos de apontamento phi_hat (K,) para feixes adaptativos.

    Gm[k, i] = ganho do feixe do UE k (no AP serving_ap[k]) na direção real do UE i.
    """
    from .antennas import mrc_gain, ula_2d_gain

    K = phi.shape[0]
    if K == 0:
        return np.zeros((0, 0), dtype=float), np.zeros(0, dtype=float)

    theta_true = phi[np.arange(K), serving_ap]
    if aoa_noise_rad is not None:
        phi_hat = theta_true + np.asarray(aoa_noise_rad, dtype=float)
    elif aoa_err_deg > 0.0:
        noise = rng.normal(0.0, 1.0, size=K) if rng is not None else np.random.randn(K)
        phi_hat = theta_true + np.deg2rad(aoa_err_deg) * noise
    else:
        phi_hat = theta_true.copy()

    # phi_dir[k, i] = azimute do UE i visto pelo AP servidor do UE k
    phi_dir = phi[:, serving_ap].T
    if array_type == "ula":
        Gm = ula_2d_gain(phi_hat[:, None], phi_dir, L=L)
    else:
        Gm = mrc_gain(phi_hat[:, None], phi_dir, L=L)
    return Gm, phi_hat


def adaptive_gains(
    ues: list,
    aps: list,
    L: int = 8,
    aoa_err_deg: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Wrapper compatível com objetos OO (UE/AP) para Beamforming adaptativo MRC (UCA).
    Retorna Gm (K, K).
    """
    ue_xy = _to_coords(ues)
    ap_xy = _to_coords(aps)
    phi = angle_matrix(ue_xy, ap_xy)
    serving_ap = np.array([ue.ap.id for ue in ues], dtype=int)
    Gm, _ = adaptive_gains_vec(phi, serving_ap, L=L, aoa_err_deg=aoa_err_deg, rng=rng)
    return Gm


# ---------------------------------------------------------------------------
# Canal Dinâmico Correlacionado no Tempo — Filtros AR-1 (Requisito R3)
# ---------------------------------------------------------------------------


def _broadcast_rho(rho: float | np.ndarray, K: int, M: int, name: str) -> np.ndarray:
    """Normaliza coeficiente AR-1 para shape broadcastável a (K, M) com clamp em [-1, 1]."""
    arr = np.asarray(rho, dtype=float)
    if arr.ndim == 0:
        out = arr.reshape(1, 1)
    elif arr.ndim == 1:
        if arr.shape[0] != K:
            raise ValueError(f"{name} 1D deve ter tamanho K={K}, recebido {arr.shape[0]}")
        out = arr[:, None]
    elif arr.ndim == 2:
        if arr.shape != (K, M):
            raise ValueError(f"{name} 2D deve ter shape ({K}, {M}), recebido {arr.shape}")
        out = arr
    else:
        raise ValueError(f"{name} deve ser escalar, 1D ou 2D; recebido ndim={arr.ndim}")
    return np.clip(out, -1.0, 1.0)


def compute_ar1_coefficients(
    velocity_ms: float | np.ndarray,
    dt_s: float,
    d_corr_m: float = 20.0,
    carrier_hz: float = 3.5e9,
    rho_s_override: Optional[float | np.ndarray] = None,
    rho_f_override: Optional[float | np.ndarray] = None,
    abs_jakes: bool = False,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """
    Calcula os coeficientes de correlação temporal AR-1 para shadowing (Gudmundson)
    e fast fading (Jakes):

        ρ_s = exp(-(v · Δt) / d_corr)
        ρ_f = J_0(2π · (v · f_c / c) · Δt)   [ou |J_0(...)| se abs_jakes=True]

    Suporta `velocity_ms` escalar ou vetor 1D (K,). Quando `abs_jakes=False`,
    `ρ_f` pode ser negativo (ex.: 50 km/h, 3.5 GHz, Δt = 10 ms ⇒ J_0 ≈ -0.25).
    Ambos os coeficientes são limitados a [-1.0, 1.0] (suportando v = 0 ⇒ ρ = 1.0).
    """
    dt_f = float(dt_s)
    d_corr_f = float(d_corr_m)
    fc_f = float(carrier_hz)
    if dt_f < 0.0:
        raise ValueError(f"dt_s deve ser >= 0, recebido {dt_s}")
    if d_corr_f <= 0.0:
        raise ValueError(f"d_corr_m deve ser > 0, recebido {d_corr_m}")
    if fc_f < 0.0:
        raise ValueError(f"carrier_hz deve ser >= 0, recebido {carrier_hz}")

    v_arr = np.asarray(velocity_ms, dtype=float)
    if np.any(v_arr < 0.0):
        raise ValueError("velocity_ms deve ser >= 0 para todos os UEs.")

    is_scalar = (
        v_arr.ndim == 0
        and (rho_s_override is None or np.ndim(rho_s_override) == 0)
        and (rho_f_override is None or np.ndim(rho_f_override) == 0)
    )

    if rho_s_override is not None:
        rho_s = np.clip(np.asarray(rho_s_override, dtype=float), -1.0, 1.0)
    else:
        rho_s = np.clip(np.exp(-(v_arr * dt_f) / d_corr_f), -1.0, 1.0)

    if rho_f_override is not None:
        rho_f = np.clip(np.asarray(rho_f_override, dtype=float), -1.0, 1.0)
    else:
        f_doppler = v_arr * fc_f / _SPEED_OF_LIGHT_MPS
        rho_f = np.asarray(j0(2.0 * np.pi * f_doppler * dt_f), dtype=float)
        if abs_jakes:
            rho_f = np.abs(rho_f)
        rho_f = np.clip(rho_f, -1.0, 1.0)

    if is_scalar:
        return float(rho_s), float(rho_f)

    target_shape = np.broadcast_shapes(v_arr.shape, rho_s.shape, rho_f.shape)
    return (
        np.array(np.broadcast_to(rho_s, target_shape), dtype=float, copy=True),
        np.array(np.broadcast_to(rho_f, target_shape), dtype=float, copy=True),
    )


@dataclass
class DynamicChannelState:
    """
    Estado instantâneo dos filtros AR-1 de canal dinâmico (K × M enlaces):
      - `z_shad`: variável Gaussiana do shadowing em **Neper** (E[z] = 0, Var[z] = σ_x²).
      - `shad_lin`: ganho linear de shadowing `exp(z_shad)`.
      - `h_ray`: envoltória complexa Rayleigh (E[h] = 0, E[|h|²] = 2·σ_r² = 1.0 p/ σ_r = 1/√2).
      - `ray_sq`: ganho em potência `h_ray.real² + h_ray.imag²`.
    """

    z_shad: np.ndarray
    shad_lin: np.ndarray
    h_ray: np.ndarray
    ray_sq: np.ndarray
    rho_s: np.ndarray
    innov_s: np.ndarray
    rho_f: np.ndarray
    innov_r: np.ndarray
    sigma_x: float
    sigma_r: float
    use_shadowing: bool
    use_rayleigh: bool


def init_dynamic_channel(
    K: int,
    M: int,
    rho_s: float | np.ndarray = 0.0,
    rho_f: float | np.ndarray = 0.0,
    sigma_x: float = SIGMA_X,
    sigma_r: float = SIGMA_R,
    use_shadowing: bool = True,
    use_rayleigh: bool = True,
    rng_shadowing: Optional[np.random.Generator] = None,
    rng_fading: Optional[np.random.Generator] = None,
) -> DynamicChannelState:
    """
    Inicializa o estado estacionário dos filtros AR-1 de shadowing (Neper)
    e fast fading complexo (Rayleigh/Jakes) para K UEs e M APs.

    Quando `use_shadowing=False` (ou `sigma_x <= 0`) ou `use_rayleigh=False`,
    as matrizes correspondentes são preenchidas com `1.0` sem consumir os RNGs.
    """
    n_k, n_m = int(K), int(M)
    sig_x = float(sigma_x)
    sig_r = float(sigma_r)
    if n_k < 0 or n_m < 0:
        raise ValueError(f"K e M devem ser >= 0, recebidos K={K}, M={M}")
    if sig_x < 0.0:
        raise ValueError(f"sigma_x deve ser >= 0, recebido {sigma_x}")
    if sig_r <= 0.0:
        raise ValueError(f"sigma_r deve ser > 0, recebido {sigma_r}")

    rho_s_arr = _broadcast_rho(rho_s, n_k, n_m, "rho_s")
    rho_f_arr = _broadcast_rho(rho_f, n_k, n_m, "rho_f")
    innov_s = np.sqrt(np.maximum(1.0 - rho_s_arr * rho_s_arr, 0.0)) * sig_x
    innov_r = np.sqrt(np.maximum(1.0 - rho_f_arr * rho_f_arr, 0.0)) * sig_r

    if use_shadowing and sig_x > 0.0 and n_k > 0 and n_m > 0:
        gen_s = rng_shadowing if rng_shadowing is not None else np.random.default_rng()
        z_shad = gen_s.normal(0.0, sig_x, size=(n_k, n_m))
        shad_lin = np.exp(z_shad)
    else:
        z_shad = np.zeros((n_k, n_m), dtype=float)
        shad_lin = np.ones((n_k, n_m), dtype=float)

    if use_rayleigh and n_k > 0 and n_m > 0:
        gen_f = rng_fading if rng_fading is not None else np.random.default_rng()
        w_re = gen_f.standard_normal((n_k, n_m))
        w_im = gen_f.standard_normal((n_k, n_m))
        h_ray = sig_r * (w_re + 1j * w_im)
        ray_sq = h_ray.real * h_ray.real + h_ray.imag * h_ray.imag
    else:
        h_ray = np.ones((n_k, n_m), dtype=np.complex128)
        ray_sq = np.ones((n_k, n_m), dtype=float)

    return DynamicChannelState(
        z_shad=z_shad,
        shad_lin=shad_lin,
        h_ray=h_ray,
        ray_sq=ray_sq,
        rho_s=rho_s_arr,
        innov_s=innov_s,
        rho_f=rho_f_arr,
        innov_r=innov_r,
        sigma_x=sig_x,
        sigma_r=sig_r,
        use_shadowing=bool(use_shadowing),
        use_rayleigh=bool(use_rayleigh),
    )


def step_dynamic_channel(
    state: DynamicChannelState,
    rng_shadowing: Optional[np.random.Generator] = None,
    rng_fading: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Avança em 1 passo temporal os filtros AR-1 em `state` (atualização in-place)
    e retorna `(shad_lin, ray_sq)` com shape `(K, M)`.

    Preserva estacionariedade estrita:
      - `z_shad[n] = ρ_s · z_shad[n-1] + sqrt(1 - ρ_s²) · σ_x · w_s[n]` (em Neper)
      - `h_ray[n]  = ρ_f · h_ray[n-1]  + sqrt(1 - ρ_f²) · σ_r · (w_I[n] + j·w_Q[n])`
    """
    if state.use_shadowing and state.sigma_x > 0.0 and state.z_shad.size > 0:
        if np.any(state.innov_s > 0.0):
            gen_s = rng_shadowing if rng_shadowing is not None else np.random.default_rng()
            w_s = gen_s.standard_normal(state.z_shad.shape)
            state.z_shad = state.rho_s * state.z_shad + state.innov_s * w_s
        else:
            state.z_shad = state.rho_s * state.z_shad
        state.shad_lin = np.exp(state.z_shad)

    if state.use_rayleigh and state.h_ray.size > 0:
        if np.any(state.innov_r > 0.0):
            gen_f = rng_fading if rng_fading is not None else np.random.default_rng()
            w_re = gen_f.standard_normal(state.h_ray.shape)
            w_im = gen_f.standard_normal(state.h_ray.shape)
            state.h_ray = state.rho_f * state.h_ray + state.innov_r * (w_re + 1j * w_im)
        else:
            state.h_ray = state.rho_f * state.h_ray
        state.ray_sq = state.h_ray.real * state.h_ray.real + state.h_ray.imag * state.h_ray.imag

    return state.shad_lin, state.ray_sq
