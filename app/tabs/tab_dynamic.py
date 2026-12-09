# ---------------------------------------------------------------------------
# app/tabs/tab_dynamic.py — Aba "Simulação Dinâmica & Dataset" (Visualização)
# ---------------------------------------------------------------------------

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulator.antennas import compute_beam_lobe_xy
from simulator.dataset_io import load_run_metadata, load_run_npz, save_run_npz
from simulator.dynamic_plots import plot_system_summary, plot_ue_xray
from simulator.dynamic_sim import (
    EVENT_COLUMNS,
    DynamicSimResult,
    PowerCalibrationResult,
    calibrate_fixed_power,
    run_dynamic_simulation,
)
from simulator.schemas import DynamicSimConfig, SimulationConfig

DEFAULT_DATASET_DIR = Path("outputs/dynamic_demo")
MAX_ANIM_FRAMES = 250
MAX_EVENT_ROWS = 2000

_TRAJ_PALETTE: tuple[str, ...] = (
    "#0284c7",
    "#ea580c",
    "#059669",
    "#e11d48",
    "#7c3aed",
    "#ca8a04",
    "#0891b2",
    "#db2777",
    "#65a30d",
    "#4f46e5",
    "#0d9488",
    "#b45309",
    "#9333ea",
    "#be123c",
    "#1d4ed8",
    "#15803d",
)

_EVENT_LABELS: dict[str, str] = {
    "ho_triggered": "HO disparado",
    "ho_completed": "HO concluído",
    "beam_triggered": "Beam disparado",
    "beam_switch": "Beam concluído",
    "ping_pong": "Ping-pong",
    "rlf_triggered": "RLF disparado",
    "outage": "Outage",
}

_DEFAULT_TABLE_EVENTS: tuple[str, ...] = (
    "ho_triggered",
    "ho_completed",
    "ping_pong",
    "beam_switch",
    "rlf_triggered",
)

DYNAMIC_PRESETS: dict[str, Optional[dict[str, Any]]] = {
    "⭐ Opção 4 — SMB 32×64 (23,13 dBm)": {
        "M": 16,
        "K": 16,
        "area_m": 1000.0,
        "antenna_model": "smb",
        "L": 32,
        "J": 64,
        "p_fixed_dbm": 23.125,
        "velocity_kmh": 50.0,
        "use_shadowing": True,
        "sigma_x": 2.0,
        "use_rayleigh": True,
    },
    "Opção 3 — SMB 32×32 (27,50 dBm)": {
        "M": 16,
        "K": 16,
        "area_m": 1000.0,
        "antenna_model": "smb",
        "L": 32,
        "J": 32,
        "p_fixed_dbm": 27.5,
        "velocity_kmh": 50.0,
        "use_shadowing": True,
        "sigma_x": 2.0,
        "use_rayleigh": True,
    },
    "Referência Omni (16×16, 30 dBm)": {
        "M": 16,
        "K": 16,
        "area_m": 1000.0,
        "antenna_model": "omni",
        "L": 1,
        "J": 1,
        "p_fixed_dbm": 30.0,
        "velocity_kmh": 50.0,
        "use_shadowing": True,
        "sigma_x": 2.0,
        "use_rayleigh": True,
    },
    "Personalizado (herdar da sidebar)": None,
}

_UE_ANIM_HOVERTEMPLATE = (
    "<b>📱 UE %{customdata[0]}</b> — (%{x:.1f}, %{y:.1f}) m<br>"
    "AP servidor: <b>AP %{customdata[1]}</b> | Feixe: <b>%{customdata[2]}</b><br>"
    "SINR: <b>%{customdata[3]}</b> | SE: %{customdata[4]:.2f} bit/s/Hz<br>"
    "Status: <b>%{customdata[5]}</b><extra></extra>"
)


# ---------------------------------------------------------------------------
# Helpers puros (tempo estimado, seleção de UE, tabela de eventos e Plotly)
# ---------------------------------------------------------------------------


def _estimate_runtime_s(
    M: int,
    K: int,
    antenna_model: str,
    J: int,
    t_sim_s: float,
    dt_s: float,
) -> float:
    """Estimativa aproximada (segundos) calibrada nos benchmarks de 30 s."""
    j_eff = 1 if antenna_model == "omni" else max(1, int(J))
    n_steps = max(1.0, float(t_sim_s) / max(float(dt_s), 1e-6))
    ref_steps = 3000.0  # 30 s @ 10 ms
    load = (M * K * j_eff) / (16.0 * 16.0 * 64.0)
    per_30s = 0.45 + 3.95 * load
    return max(0.05, per_30s * (n_steps / ref_steps))


def _pick_active_ue(res: DynamicSimResult, t_window: Optional[tuple[float, float]] = None) -> int:
    """Seleciona o UE com maior atividade combinada (HO, ping-pong e outage)."""
    assert res.t_s is not None and res.events is not None
    if t_window is not None:
        sel = (res.t_s >= t_window[0] - 1e-9) & (res.t_s <= t_window[1] + 1e-9)
        if not np.any(sel):
            sel = np.ones(res.t_s.shape[0], dtype=bool)
    else:
        sel = np.ones(res.t_s.shape[0], dtype=bool)
    ho = np.sum(res.events[sel, :, 2], axis=0)
    pp = np.sum(res.events[sel, :, 5], axis=0)
    out = np.sum(res.events[sel, :, 0], axis=0)
    scores = ho + 2 * pp + (out > 10).astype(int) * 3
    return int(np.argmax(scores))


def _scan_npz_pairs(folder: Path) -> list[Path]:
    """Lista arquivos ``.npz`` em ``folder`` que possuem sidecar ``.json``."""
    if not folder.is_dir():
        return []
    pairs = [p for p in sorted(folder.glob("*.npz")) if p.with_suffix(".json").is_file()]
    return pairs


def _compute_frame_indices(
    t_all: np.ndarray,
    t_window: tuple[float, float],
    *,
    target_step_s: float = 0.1,
    max_frames: int = MAX_ANIM_FRAMES,
) -> tuple[np.ndarray, float]:
    """
    Retorna os índices de quadros dentro de ``t_window`` respeitando
    ``len(indices) <= max_frames`` (stride automático para janelas grandes).
    """
    sel = np.flatnonzero((t_all >= t_window[0] - 1e-9) & (t_all <= t_window[1] + 1e-9))
    if sel.size == 0:
        sel = np.arange(t_all.shape[0], dtype=np.intp)
    if sel.size == 1:
        return sel, 0.0

    dt_log = float(np.median(np.diff(t_all[sel])))
    base_stride = max(1, int(round(target_step_s / max(dt_log, 1e-9))))
    cap_stride = max(1, int(math.ceil(sel.size / float(max(2, max_frames)))))
    stride = max(base_stride, cap_stride)

    picked = sel[::stride]
    if picked.size > max_frames:
        lin = np.linspace(0, sel.size - 1, max_frames, dtype=np.intp)
        picked = sel[lin]
    elif picked[-1] != sel[-1] and picked.size < max_frames:
        picked = np.append(picked, sel[-1])

    eff_dt = float(np.median(np.diff(t_all[picked]))) if picked.size > 1 else dt_log
    return picked, eff_dt


def _vectorized_segments(
    x0: np.ndarray,
    y0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
) -> tuple[list[Optional[float]], list[Optional[float]]]:
    """Empacota N segmentos ``(x0,y0)->(x1,y1)`` num único par de listas com ``None``."""
    n = x0.size
    if n == 0:
        return [None], [None]
    xs = np.empty((n, 3), dtype=object)
    ys = np.empty((n, 3), dtype=object)
    xs[:, 0] = np.round(x0, 1)
    xs[:, 1] = np.round(x1, 1)
    xs[:, 2] = None
    ys[:, 0] = np.round(y0, 1)
    ys[:, 1] = np.round(y1, 1)
    ys[:, 2] = None
    return xs.ravel().tolist(), ys.ravel().tolist()


def _vectorized_trails(
    xy_hist: np.ndarray,  # (W, K, 2)
) -> tuple[list[Optional[float]], list[Optional[float]]]:
    """Empacota rastros recentes de todos os K UEs num único trace separado por ``None``."""
    W, K, _ = xy_hist.shape
    if W < 2 or K == 0:
        return [None], [None]
    xs = np.empty((K, W + 1), dtype=object)
    ys = np.empty((K, W + 1), dtype=object)
    xs[:, :W] = np.round(xy_hist[:, :, 0].T, 1)
    xs[:, W] = None
    ys[:, :W] = np.round(xy_hist[:, :, 1].T, 1)
    ys[:, W] = None
    return xs.ravel().tolist(), ys.ravel().tolist()


def _precompute_smb_unit_lobes(
    L: int,
    J: int,
    radius: float,
    *,
    n_pts: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Pré-calcula os ``J`` lóbulos SMB centrados em ``(0, 0)`` usando ``compute_beam_lobe_xy``."""
    lx = np.empty((J, n_pts), dtype=np.float64)
    ly = np.empty((J, n_pts), dtype=np.float64)
    for b in range(J):
        bx, by = compute_beam_lobe_xy(
            0.0,
            0.0,
            model="smb",
            radius=radius,
            L=L,
            J=J,
            beam_idx=b,
            n_pts=n_pts,
        )
        lx[b] = bx
        ly[b] = by
    return lx, ly


def _ue_customdata(
    ue_ids: np.ndarray,
    serv_ap: np.ndarray,
    serv_beam: np.ndarray,
    sinr_db: np.ndarray,
    se_val: np.ndarray,
    outage_flag: np.ndarray,
) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for k in ue_ids:
        ki = int(k)
        s_val = float(sinr_db[ki])
        s_txt = f"{s_val:+.2f} dB" if math.isfinite(s_val) else "Sem sinal"
        status = "Outage" if bool(outage_flag[ki]) else "Ativo"
        rows.append(
            [
                ki,
                int(serv_ap[ki]),
                int(serv_beam[ki]),
                s_txt,
                float(se_val[ki]),
                status,
            ]
        )
    return rows


def build_dynamic_animation_figure(
    res: DynamicSimResult,
    *,
    highlight_ue: int = 0,
    t_window: Optional[tuple[float, float]] = None,
    show_trails: bool = True,
    trail_s: float = 2.5,
    show_highlight_beam: bool = True,
    target_step_s: float = 0.1,
    max_frames: int = MAX_ANIM_FRAMES,
) -> tuple[go.Figure, int, float]:
    """
    Constrói a animação Plotly leve da rede móvel dinâmica.

    Usa **traces vetorizados separados por ``None``** (contagem fixa de 9 traces,
    independente de ``K``), atualizando apenas os traces dinâmicos ``[1..8]`` nos
    frames e desenhando o lóbulo SMB **somente** para o ``highlight_ue``.

    Retorna ``(fig, n_frames, eff_dt_s)``.
    """
    assert res.t_s is not None
    assert res.kpis is not None
    assert res.states_idx is not None
    assert res.events is not None

    cfg = res.config
    t_all = res.t_s.astype(np.float64)
    win = (float(t_all[0]), float(t_all[-1])) if t_window is None else t_window
    frame_idx, eff_dt = _compute_frame_indices(
        t_all, win, target_step_s=target_step_s, max_frames=max_frames
    )

    ap_xy = res.ap_xy
    area = float(cfg.area_m)
    K = cfg.K
    h_ue = min(max(0, int(highlight_ue)), K - 1)
    is_smb = cfg.antenna_model == "smb" and cfg.j_eff > 1

    dt_log = float(np.median(np.diff(t_all))) if t_all.size > 1 else float(cfg.dt_s * cfg.log_stride)
    trail_ticks = max(1, int(round(max(0.0, float(trail_s)) / max(dt_log, 1e-9))))
    trail_sub = max(1, trail_ticks // 14)  # no máximo ~15 pontos por UE no rastro

    # Pré-computa lóbulos SMB exatos apenas se ativo
    lobe_radius = area / max(2.2, math.sqrt(max(1, cfg.M)) * 1.45)
    lobes_xy: Optional[tuple[np.ndarray, np.ndarray]] = None
    if show_highlight_beam and is_smb:
        lobes_xy = _precompute_smb_unit_lobes(cfg.L, cfg.J, radius=lobe_radius, n_pts=96)

    def _frame_traces(pos_in_list: int) -> list[go.Scatter]:
        ti = int(frame_idx[pos_in_list])
        ti_prev = int(frame_idx[pos_in_list - 1]) if pos_in_list > 0 else ti

        xy = res.kpis[ti, :, 0:2].astype(np.float64)  # (K, 2)
        sinr_db = res.kpis[ti, :, 5].astype(np.float64)
        se_val = res.kpis[ti, :, 6].astype(np.float64)
        serv_ap = res.states_idx[ti, :, 0].astype(np.intp)
        serv_beam = res.states_idx[ti, :, 1].astype(np.intp)
        out_mask = res.events[ti, :, 0].astype(bool)

        # Trace 1: lóbulo SMB apenas do UE em destaque
        if lobes_xy is not None:
            ap_h = int(serv_ap[h_ue])
            b_h = int(serv_beam[h_ue]) % cfg.J
            bx = np.round(ap_xy[ap_h, 0] + lobes_xy[0][b_h], 1).tolist()
            by = np.round(ap_xy[ap_h, 1] + lobes_xy[1][b_h], 1).tolist()
        else:
            bx, by = [None], [None]

        # Trace 2: rastros recentes vetorizados (None-separated)
        if show_trails and trail_s > 0.0 and ti > 0:
            t_start_hist = max(0, ti - trail_ticks)
            hist_idx = np.arange(t_start_hist, ti + 1, trail_sub, dtype=np.intp)
            if hist_idx[-1] != ti:
                hist_idx = np.append(hist_idx, ti)
            tx, ty = _vectorized_trails(res.kpis[hist_idx, :, 0:2].astype(np.float64))
        else:
            tx, ty = [None], [None]

        # Trace 3: linhas UE -> AP servidor (demais UEs)
        other = np.arange(K, dtype=np.intp) != h_ue
        lx, ly = _vectorized_segments(
            xy[other, 0],
            xy[other, 1],
            ap_xy[serv_ap[other], 0],
            ap_xy[serv_ap[other], 1],
        )

        # Trace 4: linha UE em destaque -> AP servidor
        ap_h_idx = int(serv_ap[h_ue])
        hlx = [round(float(xy[h_ue, 0]), 1), round(float(ap_xy[ap_h_idx, 0]), 1)]
        hly = [round(float(xy[h_ue, 1]), 1), round(float(ap_xy[ap_h_idx, 1]), 1)]

        # Traces 5 & 6: UEs ativos (verde) e em outage (vermelho)
        act_ids = np.flatnonzero(~out_mask)
        out_ids = np.flatnonzero(out_mask)

        if act_ids.size > 0:
            ax_p = np.round(xy[act_ids, 0], 1).tolist()
            ay_p = np.round(xy[act_ids, 1], 1).tolist()
            a_cd = _ue_customdata(act_ids, serv_ap, serv_beam, sinr_db, se_val, out_mask)
        else:
            ax_p, ay_p, a_cd = [None], [None], []

        if out_ids.size > 0:
            ox_p = np.round(xy[out_ids, 0], 1).tolist()
            oy_p = np.round(xy[out_ids, 1], 1).tolist()
            o_cd = _ue_customdata(out_ids, serv_ap, serv_beam, sinr_db, se_val, out_mask)
        else:
            ox_p, oy_p, o_cd = [None], [None], []

        # Trace 7: marcador em destaque (UE do Raio-X)
        h_cd = _ue_customdata(
            np.array([h_ue]), serv_ap, serv_beam, sinr_db, se_val, out_mask
        )

        # Trace 8: destaque de HO concluído desde o quadro anterior
        if pos_in_list > 0:
            ho_recent = np.any(res.events[ti_prev + 1 : ti + 1, :, 2], axis=0)
        else:
            ho_recent = res.events[ti, :, 2].astype(bool)
        ho_ids = np.flatnonzero(ho_recent)
        if ho_ids.size > 0:
            hx_p = np.round(xy[ho_ids, 0], 1).tolist()
            hy_p = np.round(xy[ho_ids, 1], 1).tolist()
        else:
            hx_p, hy_p = [None], [None]

        return [
            go.Scatter(
                x=bx,
                y=by,
                mode="lines",
                fill="toself",
                fillcolor="rgba(245, 158, 11, 0.22)",
                line=dict(color="rgba(217, 119, 6, 0.85)", width=1.4),
                name=f"Feixe SMB (UE {h_ue})",
                hoverinfo="skip",
                showlegend=bool(lobes_xy is not None),
            ),
            go.Scatter(
                x=tx,
                y=ty,
                mode="lines",
                line=dict(color="rgba(100, 116, 139, 0.38)", width=1.4),
                name="Rastros recentes",
                hoverinfo="skip",
                showlegend=show_trails,
            ),
            go.Scatter(
                x=lx,
                y=ly,
                mode="lines",
                line=dict(color="rgba(56, 189, 248, 0.35)", width=1.0, dash="dot"),
                name="Enlace UE–AP",
                hoverinfo="skip",
            ),
            go.Scatter(
                x=hlx,
                y=hly,
                mode="lines",
                line=dict(color="#f59e0b", width=2.2),
                name=f"Enlace UE {h_ue}",
                hoverinfo="skip",
            ),
            go.Scatter(
                x=ax_p,
                y=ay_p,
                mode="markers",
                marker=dict(
                    size=9,
                    color="#10b981",
                    line=dict(color="#064e3b", width=1.0),
                ),
                name="UEs Ativos",
                customdata=a_cd,
                hovertemplate=_UE_ANIM_HOVERTEMPLATE if act_ids.size > 0 else None,
                hoverinfo="skip" if act_ids.size == 0 else None,
            ),
            go.Scatter(
                x=ox_p,
                y=oy_p,
                mode="markers",
                marker=dict(
                    size=10,
                    color="#ef4444",
                    symbol="circle",
                    line=dict(color="#7f1d1d", width=1.2),
                ),
                name="UEs em Outage",
                customdata=o_cd,
                hovertemplate=_UE_ANIM_HOVERTEMPLATE if out_ids.size > 0 else None,
                hoverinfo="skip" if out_ids.size == 0 else None,
            ),
            go.Scatter(
                x=[round(float(xy[h_ue, 0]), 1)],
                y=[round(float(xy[h_ue, 1]), 1)],
                mode="markers",
                marker=dict(
                    size=15,
                    color="#f59e0b",
                    symbol="star",
                    line=dict(color="#111827", width=1.0),
                ),
                name=f"UE {h_ue} (destaque)",
                customdata=h_cd,
                hovertemplate=_UE_ANIM_HOVERTEMPLATE,
            ),
            go.Scatter(
                x=hx_p,
                y=hy_p,
                mode="markers",
                marker=dict(
                    size=14,
                    color="rgba(0,0,0,0)",
                    symbol="diamond-open",
                    line=dict(color="#f97316", width=2.0),
                ),
                name="HO recente",
                hoverinfo="skip",
            ),
        ]

    # Trace 0 (estático): APs do grid
    ap_trace = go.Scatter(
        x=ap_xy[:, 0].tolist(),
        y=ap_xy[:, 1].tolist(),
        mode="markers+text",
        marker=dict(
            size=12,
            symbol="triangle-up",
            color="#1e40af",
            line=dict(color="#ffffff", width=0.8),
        ),
        text=[f"AP {m}" for m in range(cfg.M)],
        textposition="top center",
        textfont=dict(size=9, color="#1e3a8a"),
        name="APs",
        hovertemplate="<b>📡 %{text}</b><br>(%{x:.1f}, %{y:.1f}) m<extra></extra>",
    )

    init_dyn = _frame_traces(0)
    frames: list[go.Frame] = []
    slider_steps: list[dict[str, Any]] = []
    dynamic_trace_ids = list(range(1, 9))

    for pos, ti_raw in enumerate(frame_idx):
        ti = int(ti_raw)
        t_val = float(t_all[ti])
        fname = f"{t_val:.2f}"
        f_data = init_dyn if pos == 0 else _frame_traces(pos)
        frames.append(go.Frame(data=f_data, name=fname, traces=dynamic_trace_ids))
        slider_steps.append(
            {
                "label": f"{t_val:.1f}s",
                "method": "animate",
                "args": [
                    [fname],
                    {"mode": "immediate", "frame": {"duration": 0, "redraw": False}, "transition": {"duration": 0}},
                ],
            }
        )

    def _play_btn(label: str, speed_mult: float) -> dict[str, Any]:
        dur_ms = max(25, int(round((eff_dt * 1000.0) / speed_mult))) if eff_dt > 0 else 80
        return {
            "label": label,
            "method": "animate",
            "args": [
                None,
                {
                    "frame": {"duration": dur_ms, "redraw": False},
                    "transition": {"duration": 0},
                    "fromcurrent": True,
                    "mode": "immediate",
                },
            ],
        }

    ant_txt = "Omni" if cfg.antenna_model == "omni" else f"SMB {cfg.L}×{cfg.J}"
    fig = go.Figure(data=[ap_trace, *init_dyn], frames=frames)
    fig.update_layout(
        title=dict(
            text=(
                f"Filme da Rede — {ant_txt} | M={cfg.M}, K={cfg.K}, "
                f"v={cfg.velocity_kmh:g} km/h, P_tx={cfg.p_fixed_dbm:.2f} dBm "
                f"(UE {h_ue} em destaque)"
            ),
            x=0.01,
            xanchor="left",
            font=dict(size=14),
        ),
        height=640,
        margin=dict(l=46, r=24, t=72, b=78),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.05)",
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="center", x=0.5),
        xaxis=dict(
            title="x (m)",
            range=[-0.03 * area, 1.03 * area],
            showgrid=True,
            gridcolor="rgba(148,163,184,0.22)",
            constrain="domain",
        ),
        yaxis=dict(
            title="y (m)",
            range=[-0.03 * area, 1.03 * area],
            scaleanchor="x",
            scaleratio=1,
            showgrid=True,
            gridcolor="rgba(148,163,184,0.22)",
        ),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.0,
                "y": -0.09,
                "xanchor": "left",
                "yanchor": "top",
                "showactive": False,
                "pad": {"r": 6, "t": 6},
                "buttons": [
                    _play_btn("▶ 1×", 1.0),
                    _play_btn("⏩ 3×", 3.0),
                    _play_btn("⏭ 8×", 8.0),
                    {
                        "label": "⏸ Pausa",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": False},
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.34,
                "len": 0.65,
                "y": -0.08,
                "yanchor": "top",
                "pad": {"b": 8, "t": 12},
                "currentvalue": {"prefix": "Tempo: ", "suffix": " s", "font": {"size": 12}},
                "steps": slider_steps,
            }
        ],
    )
    return fig, int(frame_idx.size), eff_dt


def build_all_trajectories_figure(
    res: DynamicSimResult,
    *,
    highlight_ue: int = 0,
    t_window: Optional[tuple[float, float]] = None,
    max_pts_per_ue: int = 400,
) -> go.Figure:
    """Mapa 2D estático interativo com as trajetórias de todos os ``K`` UEs."""
    assert res.t_s is not None and res.kpis is not None
    cfg = res.config
    t_all = res.t_s.astype(np.float64)
    if t_window is not None:
        sel = np.flatnonzero((t_all >= t_window[0] - 1e-9) & (t_all <= t_window[1] + 1e-9))
        if sel.size == 0:
            sel = np.arange(t_all.shape[0], dtype=np.intp)
    else:
        sel = np.arange(t_all.shape[0], dtype=np.intp)

    stride = max(1, int(math.ceil(sel.size / float(max(2, max_pts_per_ue)))))
    idx = sel[::stride]
    if idx[-1] != sel[-1]:
        idx = np.append(idx, sel[-1])

    area = float(cfg.area_m)
    h_ue = min(max(0, int(highlight_ue)), cfg.K - 1)
    fig = go.Figure()

    for k in range(cfg.K):
        color = _TRAJ_PALETTE[k % len(_TRAJ_PALETTE)]
        is_hi = k == h_ue
        xk = np.round(res.kpis[idx, k, 0], 1)
        yk = np.round(res.kpis[idx, k, 1], 1)
        fig.add_trace(
            go.Scatter(
                x=xk,
                y=yk,
                mode="lines",
                line=dict(color=("#f59e0b" if is_hi else color), width=(3.2 if is_hi else 1.4)),
                opacity=(1.0 if is_hi else 0.72),
                name=f"UE {k} ⭐" if is_hi else f"UE {k}",
                hovertemplate=f"<b>UE {k}</b> — (%{{x:.1f}}, %{{y:.1f}}) m<extra></extra>",
            )
        )

    # Marcadores de início/fim em 2 traces vetorizados
    fig.add_trace(
        go.Scatter(
            x=np.round(res.kpis[idx[0], :, 0], 1),
            y=np.round(res.kpis[idx[0], :, 1], 1),
            mode="markers",
            marker=dict(size=7, color="#10b981", symbol="circle"),
            name="Início",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.round(res.kpis[idx[-1], :, 0], 1),
            y=np.round(res.kpis[idx[-1], :, 1], 1),
            mode="markers",
            marker=dict(size=7, color="#111827", symbol="square"),
            name="Fim",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res.ap_xy[:, 0],
            y=res.ap_xy[:, 1],
            mode="markers+text",
            marker=dict(size=12, symbol="triangle-up", color="#1e40af"),
            text=[f"AP {m}" for m in range(cfg.M)],
            textposition="top center",
            textfont=dict(size=9, color="#1e3a8a"),
            name="APs",
            hovertemplate="<b>📡 %{text}</b><br>(%{x:.1f}, %{y:.1f}) m<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=(
                f"Trajetórias completas ({cfg.K} UEs) — janela "
                f"[{t_all[idx[0]]:.1f}, {t_all[idx[-1]]:.1f}] s "
                "(clique na legenda para isolar um UE)"
            ),
            x=0.01,
            xanchor="left",
            font=dict(size=14),
        ),
        height=600,
        margin=dict(l=46, r=24, t=54, b=46),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.05)",
        hovermode="closest",
        xaxis=dict(
            title="x (m)",
            range=[-0.03 * area, 1.03 * area],
            showgrid=True,
            gridcolor="rgba(148,163,184,0.22)",
        ),
        yaxis=dict(
            title="y (m)",
            range=[-0.03 * area, 1.03 * area],
            scaleanchor="x",
            scaleratio=1,
            showgrid=True,
            gridcolor="rgba(148,163,184,0.22)",
        ),
    )
    return fig


def build_events_dataframe(
    res: DynamicSimResult,
    *,
    selected_events: list[str],
    ue_filter: Optional[int] = None,
    t_window: Optional[tuple[float, float]] = None,
    max_rows: int = MAX_EVENT_ROWS,
) -> tuple[pd.DataFrame, int]:
    """
    Constrói tabela filtrável de eventos a partir das 7 colunas de ``EVENT_COLUMNS``.
    Retorna ``(df_truncado, total_ocorrencias)``.
    """
    cols_out = [
        "Tempo (s)",
        "UE",
        "Evento",
        "AP servidor",
        "Feixe servidor",
        "Alvo HO (AP)",
        "Alvo feixe",
        "SINR (dB)",
        "P_tx (dBm)",
    ]
    if not selected_events or res.events is None or res.t_s is None:
        return pd.DataFrame(columns=cols_out), 0

    assert res.states_idx is not None and res.actions is not None and res.kpis is not None

    t_all = res.t_s.astype(np.float64)
    if t_window is not None:
        t_mask = (t_all >= t_window[0] - 1e-9) & (t_all <= t_window[1] + 1e-9)
    else:
        t_mask = np.ones(t_all.shape[0], dtype=bool)
    t_indices = np.flatnonzero(t_mask)
    if t_indices.size == 0:
        return pd.DataFrame(columns=cols_out), 0

    col_map = {name: i for i, name in enumerate(EVENT_COLUMNS)}
    valid_ev_names = [e for e in selected_events if e in col_map]
    ev_cols = [col_map[e] for e in valid_ev_names]
    if not ev_cols:
        return pd.DataFrame(columns=cols_out), 0

    if ue_filter is not None:
        ue_slice = slice(ue_filter, ue_filter + 1)
        ue_offset = int(ue_filter)
    else:
        ue_slice = slice(None)
        ue_offset = 0

    sub = res.events[t_indices, ue_slice, :][:, :, ev_cols]  # (T_s, K_s, E)
    ts_rel, ks_rel, es_rel = np.nonzero(sub)
    total = int(ts_rel.size)
    if total == 0:
        return pd.DataFrame(columns=cols_out), 0

    order = np.argsort(ts_rel, kind="stable")[:max_rows]
    ti = t_indices[ts_rel[order]]
    ki = ks_rel[order] + ue_offset
    ev_names = [
        _EVENT_LABELS.get(valid_ev_names[int(e)], valid_ev_names[int(e)])
        for e in es_rel[order]
    ]

    df = pd.DataFrame(
        {
            "Tempo (s)": np.round(t_all[ti], 3),
            "UE": ki.astype(int),
            "Evento": ev_names,
            "AP servidor": res.states_idx[ti, ki, 0].astype(int),
            "Feixe servidor": res.states_idx[ti, ki, 1].astype(int),
            "Alvo HO (AP)": res.actions[ti, ki, 0].astype(int),
            "Alvo feixe": res.actions[ti, ki, 1].astype(int),
            "SINR (dB)": np.round(res.kpis[ti, ki, 5].astype(np.float64), 2),
            "P_tx (dBm)": np.round(res.kpis[ti, ki, 7].astype(np.float64), 2),
        }
    )
    return df, total


def _default_run_tag(cfg: DynamicSimConfig) -> str:
    ant = f"smb_L{cfg.L}_J{cfg.J}" if cfg.antenna_model == "smb" else "omni"
    return f"{ant}_M{cfg.M}_K{cfg.K}_v{int(round(cfg.velocity_kmh))}_{int(round(cfg.t_sim_s))}s_seed{cfg.seed}"


# ---------------------------------------------------------------------------
# Renderização principal da aba
# ---------------------------------------------------------------------------


def render_tab_dynamic(sidebar_config: SimulationConfig) -> None:
    """Renderiza a aba fixa ``🎬 Simulação Dinâmica & Dataset``."""
    st.subheader("🎬 Simulação Dinâmica & Dataset (AR-1 + L3 + A3 + Lag ΔT)")
    st.caption(
        "Modo visual e diagnóstico reaproveitando o motor passo a passo (`src/simulator/dynamic_sim.py`). "
        "Para campanhas pesadas com várias seeds, execute via terminal (`run_dynamic_demo.py`) e carregue o `.npz` abaixo."
    )

    # Aplica P_tx pendente vindo do calibrador antes de instanciar widgets
    pending_ptx = st.session_state.pop("_dyn_pending_ptx", None)
    if pending_ptx is not None:
        st.session_state["dyn_p_tx"] = float(pending_ptx)

    preset_names = list(DYNAMIC_PRESETS.keys())
    if "dyn_preset" not in st.session_state:
        st.session_state["dyn_preset"] = preset_names[0]
    if "dyn_ant_model" not in st.session_state:
        st.session_state["dyn_ant_model"] = "smb"
    if "dyn_p_tx" not in st.session_state:
        st.session_state["dyn_p_tx"] = 23.125
    if "dyn_vel_kmh" not in st.session_state:
        st.session_state["dyn_vel_kmh"] = 50.0
    if "dyn_t_sim_s" not in st.session_state:
        st.session_state["dyn_t_sim_s"] = 30.0
    if "dyn_warmup_s" not in st.session_state:
        st.session_state["dyn_warmup_s"] = 5.0
    if "dyn_last_preset" not in st.session_state:
        st.session_state["dyn_last_preset"] = st.session_state["dyn_preset"]

    # Resumo compacto dos parâmetros herdados da sidebar
    sb_shad = f"σ_X={sidebar_config.channel.sigma_x:g} Np" if sidebar_config.channel.use_shadowing else "OFF"
    sb_ray = "ON" if sidebar_config.channel.use_rayleigh else "OFF"
    st.caption(
        f"**Sidebar atual:** `M={sidebar_config.M}` APs | `K={sidebar_config.K}` UEs | "
        f"Área `{sidebar_config.area_m:g} m` | `L={sidebar_config.antenna.L}, J={sidebar_config.antenna.J}` | "
        f"Shadowing `{sb_shad}` | Rayleigh `{sb_ray}` | `seed={sidebar_config.seed}`"
    )

    # ------------------------------------------------------------------
    # 1. Controles de execução + Presets
    # ------------------------------------------------------------------
    with st.expander("⚙️ Configuração da Simulação Dinâmica", expanded=True):
        c_pre, c_ant, c_ptx, c_vel, c_tsim = st.columns([2.2, 1.0, 1.1, 1.0, 1.0])
        preset_sel = c_pre.selectbox(
            "Preset rápido",
            options=preset_names,
            key="dyn_preset",
            help="Presets prontos fixam M, K, L, J e canal para demonstrações em 1 clique; "
            "'Personalizado' herda esses valores da barra lateral.",
        )

        # Se mudou de preset, sincroniza defaults de antena/P_tx/velocidade na hora
        if preset_sel != st.session_state.get("dyn_last_preset"):
            st.session_state["dyn_last_preset"] = preset_sel
            pdata_sync = DYNAMIC_PRESETS[preset_sel]
            if pdata_sync is not None:
                st.session_state["dyn_ant_model"] = pdata_sync["antenna_model"]
                st.session_state["dyn_p_tx"] = float(pdata_sync["p_fixed_dbm"])
                st.session_state["dyn_vel_kmh"] = float(pdata_sync["velocity_kmh"])

        pdata = DYNAMIC_PRESETS[preset_sel]
        is_preset_locked = pdata is not None

        ant_model = c_ant.selectbox(
            "Antena",
            options=["smb", "omni"],
            format_func=lambda k: "SMB" if k == "smb" else "Omni",
            disabled=is_preset_locked,
            key="dyn_ant_model",
        )
        p_tx_dbm = c_ptx.number_input(
            "P_tx fixa (dBm)",
            min_value=-20.0,
            max_value=40.0,
            step=0.5,
            format="%.3f",
            key="dyn_p_tx",
        )
        vel_kmh = c_vel.number_input(
            "Velocidade (km/h)",
            min_value=0.0,
            max_value=300.0,
            step=5.0,
            key="dyn_vel_kmh",
        )
        t_sim_s = c_tsim.number_input(
            "Duração (s)",
            min_value=1.0,
            max_value=300.0,
            step=5.0,
            key="dyn_t_sim_s",
        )

        # Resolve parâmetros efetivos (preset sobrescreve apenas na aba)
        if pdata is not None:
            eff_M = int(pdata["M"])
            eff_K = int(pdata["K"])
            eff_area = float(pdata["area_m"])
            eff_L = int(pdata["L"])
            eff_J = int(pdata["J"])
            eff_use_shad = bool(pdata["use_shadowing"])
            eff_sigma_x = float(pdata["sigma_x"])
            eff_use_ray = bool(pdata["use_rayleigh"])
            eff_ant = str(pdata["antenna_model"])
            origin_txt = "Preset"
        else:
            eff_M = int(sidebar_config.M)
            eff_K = int(sidebar_config.K)
            eff_area = float(sidebar_config.area_m)
            eff_L = int(sidebar_config.antenna.L)
            eff_J = int(sidebar_config.antenna.J)
            eff_use_shad = bool(sidebar_config.channel.use_shadowing)
            eff_sigma_x = float(sidebar_config.channel.sigma_x)
            eff_use_ray = bool(sidebar_config.channel.use_rayleigh)
            eff_ant = str(ant_model)
            origin_txt = "Sidebar"

        eff_seed = int(sidebar_config.seed)
        ant_desc = "Omni (J=1)" if eff_ant == "omni" else f"SMB {eff_L}×{eff_J}"
        st.caption(
            f"**Efetivo ({origin_txt}):** `M={eff_M}`, `K={eff_K}`, `{eff_area:g}×{eff_area:g} m`, "
            f"`{ant_desc}`, `σ_X={eff_sigma_x:g} Np` ({'ON' if eff_use_shad else 'OFF'}), "
            f"Rayleigh {'ON' if eff_use_ray else 'OFF'}, `seed={eff_seed}`"
        )

        with st.expander("🔧 Parâmetros avançados (AR-1, L3, Evento A3, Lag ΔT e RLF)", expanded=False):
            a1, a2, a3, a4, a5 = st.columns(5)
            dt_ms = a1.selectbox("Passo dt (ms)", options=[10.0, 20.0, 50.0], index=0, key="dyn_dt_ms")
            warmup_raw = a2.number_input(
                "Warm-up (s)", min_value=0.0, max_value=60.0, step=1.0, key="dyn_warmup_s"
            )
            l3_alpha = a3.number_input(
                "Filtro L3 (α)", min_value=0.01, max_value=1.0, value=0.2, step=0.05, key="dyn_l3_alpha"
            )
            est_noise = a4.number_input(
                "Ruído RSSI (dB)", min_value=0.0, max_value=10.0, value=0.0, step=0.5, key="dyn_est_noise"
            )
            expert_mode = a5.selectbox(
                "Expert (gabarito)",
                options=["large_scale", "instant"],
                index=0,
                key="dyn_expert_mode",
            )

            b1, b2, b3, b4, b5 = st.columns(5)
            hyst_db = b1.number_input(
                "Histerese A3 (dB)", min_value=0.0, max_value=15.0, value=3.0, step=0.5, key="dyn_hyst"
            )
            ttt_ms = b2.number_input(
                "TTT (ms)", min_value=0.0, max_value=2000.0, value=80.0, step=20.0, key="dyn_ttt"
            )
            ho_lag_ms = b3.number_input(
                "Lag HO ΔT (ms)", min_value=0.0, max_value=1000.0, value=100.0, step=20.0, key="dyn_ho_lag"
            )
            beam_hyst = b4.number_input(
                "Histerese Beam (dB)", min_value=0.0, max_value=10.0, value=1.0, step=0.5, key="dyn_beam_hyst"
            )
            beam_lag_ms = b5.number_input(
                "Lag Beam (ms)", min_value=0.0, max_value=1000.0, value=100.0, step=20.0, key="dyn_beam_lag"
            )

            c1, c2, c3, c4, c5 = st.columns(5)
            d_corr_m = c1.number_input(
                "d_corr (m)", min_value=1.0, max_value=200.0, value=20.0, step=5.0, key="dyn_dcorr"
            )
            fc_ghz = c2.number_input(
                "Portadora (GHz)", min_value=0.5, max_value=60.0, value=3.5, step=0.5, key="dyn_fc"
            )
            t_dir_s = c3.number_input(
                "Intervalo curva (s)", min_value=0.5, max_value=60.0, value=5.0, step=1.0, key="dyn_tdir"
            )
            p_turn = c4.number_input(
                "Prob. curva", min_value=0.0, max_value=1.0, value=0.2, step=0.05, key="dyn_pturn"
            )
            pp_win_s = c5.number_input(
                "Janela PP (s)", min_value=0.0, max_value=10.0, value=1.0, step=0.25, key="dyn_pp_win"
            )

            d1, d2, d3, d4 = st.columns(4)
            turn_mode = d1.selectbox(
                "Modo curva ±45°", options=["discrete", "continuous"], index=0, key="dyn_turn_mode"
            )
            abs_jakes = d2.checkbox("Usar |J₀| (abs_jakes)", value=False, key="dyn_abs_jakes")
            enable_rlf = d3.checkbox("Ativar RLF emergencial", value=False, key="dyn_enable_rlf")
            rlf_win_ms = d4.number_input(
                "Janela RLF (ms)",
                min_value=20.0,
                max_value=2000.0,
                value=200.0,
                step=50.0,
                disabled=not enable_rlf,
                key="dyn_rlf_win",
            )
            log_raw_rssi = st.checkbox(
                "Salvar também RSSI bruto dos vizinhos (log_raw_rssi)",
                value=False,
                key="dyn_log_raw",
            )

        dt_s = float(dt_ms) / 1000.0
        eff_warmup = min(float(warmup_raw), max(0.0, float(t_sim_s) - dt_s))
        if float(warmup_raw) >= float(t_sim_s):
            st.info(
                f"Warm-up ajustado automaticamente para **{eff_warmup:.2f} s** "
                f"(deve ser menor que `t_sim = {t_sim_s:g} s`)."
            )

        dyn_cfg = DynamicSimConfig(
            M=eff_M,
            K=eff_K,
            area_m=eff_area,
            d_0=float(sidebar_config.channel.d_0),
            dt_s=dt_s,
            t_sim_s=float(t_sim_s),
            warmup_s=eff_warmup,
            seed=eff_seed,
            log_raw_rssi=bool(log_raw_rssi),
            pathloss_exp=float(sidebar_config.channel.pathloss_exp),
            k_const=float(sidebar_config.channel.k_const),
            b_total_hz=float(sidebar_config.channel.b_total_hz),
            k_0=float(sidebar_config.channel.k_0),
            use_shadowing=eff_use_shad,
            sigma_x=eff_sigma_x,
            use_rayleigh=eff_use_ray,
            sigma_r=float(sidebar_config.channel.sigma_r),
            d_corr_m=float(d_corr_m),
            carrier_hz=float(fc_ghz) * 1e9,
            abs_jakes=bool(abs_jakes),
            velocity_kmh=float(vel_kmh),
            t_dir_s=float(t_dir_s),
            p_turn=float(p_turn),
            turn_angle_mode=str(turn_mode),  # type: ignore[arg-type]
            antenna_model=eff_ant,  # type: ignore[arg-type]
            L=eff_L,
            J=eff_J,
            est_noise_std_db=float(est_noise),
            l3_alpha=float(l3_alpha),
            expert_mode=str(expert_mode),  # type: ignore[arg-type]
            hysteresis_db=float(hyst_db),
            ttt_ms=float(ttt_ms),
            ho_lag_ms=float(ho_lag_ms),
            beam_hysteresis_db=float(beam_hyst),
            beam_lag_ms=float(beam_lag_ms),
            enable_rlf_ho=bool(enable_rlf),
            rlf_window_ms=float(rlf_win_ms),
            ping_pong_window_s=float(pp_win_s),
            outage_sinr_db=float(sidebar_config.power_control.gamma_min_db),
            gamma_max_db=float(sidebar_config.power_control.gamma_max_db),
            apply_physical_limits=bool(sidebar_config.power_control.apply_physical_limits),
            power_mode="fixed",
            p_fixed_dbm=float(p_tx_dbm),
            save_logs=True,
            record_expert=True,
        )

        est_s = _estimate_runtime_s(eff_M, eff_K, eff_ant, eff_J, float(t_sim_s), dt_s)
        btn_col, info_col = st.columns([1.4, 2.6])
        run_clicked = btn_col.button(
            "▶ Rodar Simulação Dinâmica",
            type="primary",
            width="stretch",
            key="dyn_run_btn",
        )
        info_col.markdown(
            f"<div style='padding-top:8px;font-size:0.9rem;'>"
            f"⏱️ Estimativa: <b>~{est_s:.1f} s</b> ({dyn_cfg.n_steps:,} passos de {dt_ms:g} ms). "
            f"Sobrescreve apenas o resultado em memória desta aba."
            f"</div>",
            unsafe_allow_html=True,
        )

        if run_clicked:
            with st.spinner(f"Simulando {ant_desc} por {dyn_cfg.t_sim_s:g} s ({dyn_cfg.n_steps:,} passos)..."):
                t0 = time.perf_counter()
                res_new = run_dynamic_simulation(dyn_cfg)
                elapsed = time.perf_counter() - t0
            # Mantém apenas o último DynamicSimResult em memória
            st.session_state["dyn_result"] = res_new
            st.session_state["dyn_result_source"] = f"Simulado agora em {elapsed:.2f} s"
            st.session_state["dyn_result_run_id"] = st.session_state.get("dyn_result_run_id", 0) + 1
            st.session_state.pop("dyn_loaded_meta", None)
            st.toast(f"Simulação dinâmica concluída em {elapsed:.2f} s!", icon="✅")

    # ------------------------------------------------------------------
    # 2. Carregar / Salvar .npz + .json (integrado com outputs/dynamic_demo)
    # ------------------------------------------------------------------
    cur_res: Optional[DynamicSimResult] = st.session_state.get("dyn_result")
    avail_default = _scan_npz_pairs(DEFAULT_DATASET_DIR)

    with st.expander(
        f"📂 Carregar / 💾 Salvar Dataset (.npz + .json) — {len(avail_default)} arquivo(s) em `{DEFAULT_DATASET_DIR}`",
        expanded=False,
    ):
        col_load, col_save = st.columns(2)
        with col_load:
            st.markdown("**Carregar rodada salva (par `.npz` + `.json`)**")
            folder_str = st.text_input(
                "Pasta de datasets",
                value=str(DEFAULT_DATASET_DIR),
                key="dyn_load_dir",
            )
            found = _scan_npz_pairs(Path(folder_str).expanduser())
            selected_file: Optional[Path] = None
            if found:
                selected_file = st.selectbox(
                    "Arquivos encontrados",
                    options=found,
                    format_func=lambda p: f"{p.name} ({p.stat().st_size / (1024**2):.2f} MB)",
                    key="dyn_load_sel",
                )
            else:
                st.caption("Nenhum par `.npz` + `.json` encontrado nessa pasta.")

            manual_path = st.text_input(
                "Ou caminho direto (.npz, .json ou prefixo)",
                value="",
                key="dyn_load_manual",
                placeholder="ex.: outputs/dynamic_demo/smb_M16_K16_...npz",
            )
            if st.button("📂 Carregar .npz", width="stretch", key="dyn_load_btn"):
                target = Path(manual_path.strip()).expanduser() if manual_path.strip() else selected_file
                if target is None:
                    st.warning("Informe um caminho ou selecione um arquivo `.npz`.")
                else:
                    try:
                        with st.spinner(f"Carregando {target.name}..."):
                            loaded_res = load_run_npz(target)
                            loaded_meta = load_run_metadata(target)
                        st.session_state["dyn_result"] = loaded_res
                        st.session_state["dyn_loaded_meta"] = loaded_meta
                        st.session_state["dyn_result_source"] = f"Carregado: {target}"
                        st.session_state["dyn_result_run_id"] = (
                            st.session_state.get("dyn_result_run_id", 0) + 1
                        )
                        cur_res = loaded_res
                        st.success(f"Carregado com sucesso: `{target}`")
                    except Exception as exc:
                        st.error(f"Erro ao carregar dataset: {exc}")

        with col_save:
            st.markdown("**Salvar resultado atual em disco**")
            save_dir_str = st.text_input(
                "Pasta de destino",
                value=str(DEFAULT_DATASET_DIR),
                key="dyn_save_dir",
            )
            suggested_stem = _default_run_tag(cur_res.config) if cur_res is not None else _default_run_tag(dyn_cfg)
            save_stem = st.text_input(
                "Nome base (gera .npz + .json)",
                value=suggested_stem,
                key="dyn_save_stem",
            )
            save_comp = st.checkbox("Comprimir `.npz` (recomendado)", value=True, key="dyn_save_comp")
            if st.button(
                "💾 Salvar .npz + .json",
                width="stretch",
                disabled=(cur_res is None),
                key="dyn_save_btn",
            ):
                assert cur_res is not None
                stem_clean = save_stem.strip() or suggested_stem
                dest = Path(save_dir_str).expanduser() / stem_clean
                try:
                    with st.spinner("Gravando .npz e .json..."):
                        npz_p, json_p = save_run_npz(cur_res, dest, compressed=bool(save_comp))
                    mb = npz_p.stat().st_size / (1024**2)
                    st.success(f"Salvo: `{npz_p}` ({mb:.2f} MB) + `{json_p.name}`")
                except Exception as exc:
                    st.error(f"Erro ao salvar dataset: {exc}")

    # ------------------------------------------------------------------
    # 3. Calibrador rápido (recolhido — calibração pesada fica no terminal)
    # ------------------------------------------------------------------
    with st.expander("🎯 Calibrar P_tx para 10% de Outage (opcional)", expanded=False):
        st.caption(
            "Busca binária em 2 estágios (`save_logs=False`). Para calibração definitiva "
            "de `300 s × múltiplas seeds`, prefira rodar via terminal."
        )
        cc1, cc2, cc3, cc4 = st.columns(4)
        cal_target = cc1.number_input(
            "Outage alvo (%)", min_value=1.0, max_value=50.0, value=10.0, step=1.0, key="dyn_cal_target"
        )
        cal_tol = cc2.number_input(
            "Tolerância (pp)", min_value=0.05, max_value=5.0, value=0.25, step=0.05, key="dyn_cal_tol"
        )
        cal_coarse = cc3.number_input(
            "Grosso (s)", min_value=5.0, max_value=120.0, value=30.0, step=5.0, key="dyn_cal_coarse"
        )
        cal_fine = cc4.number_input(
            "Fino (s)", min_value=10.0, max_value=300.0, value=60.0, step=10.0, key="dyn_cal_fine"
        )
        cal_seeds_str = st.text_input(
            "Seeds (vírgula)", value=str(eff_seed), key="dyn_cal_seeds"
        )
        try:
            cal_seeds = tuple(int(s.strip()) for s in cal_seeds_str.split(",") if s.strip())
            if not cal_seeds:
                cal_seeds = (eff_seed,)
        except ValueError:
            cal_seeds = (eff_seed,)

        est_c = _estimate_runtime_s(eff_M, eff_K, eff_ant, eff_J, float(cal_coarse), dt_s)
        est_f = _estimate_runtime_s(eff_M, eff_K, eff_ant, eff_J, float(cal_fine), dt_s)
        est_cal_tot = 6.0 * est_c + 4.0 * est_f * len(cal_seeds)
        st.warning(
            f"Tempo estimado (pior caso, se viável): **~{est_cal_tot:.0f} s** "
            f"(se inviável em 30 dBm, aborta em ~{est_c:.1f} s)."
        )

        if st.button("🎯 Calibrar P_tx", key="dyn_cal_btn"):
            cal_warmup = min(eff_warmup, max(0.0, min(float(cal_coarse), float(cal_fine)) - dt_s))
            cal_base = DynamicSimConfig(
                **{**dyn_cfg.to_dict(), "warmup_s": cal_warmup, "t_sim_s": float(cal_fine)}
            )
            coarse_arg = float(cal_coarse) if float(cal_coarse) < float(cal_fine) else None
            with st.spinner("Calibrando potência fixa (busca binária em 2 estágios)..."):
                cal_res = calibrate_fixed_power(
                    cal_base,
                    target_outage_pct=float(cal_target),
                    tol_pp=float(cal_tol),
                    coarse_t_sim_s=coarse_arg,
                    fine_t_sim_s=float(cal_fine),
                    coarse_seeds=(cal_seeds[0],),
                    fine_seeds=cal_seeds,
                )
            st.session_state["dyn_last_cal"] = cal_res

        last_cal: Optional[PowerCalibrationResult] = st.session_state.get("dyn_last_cal")
        if last_cal is not None:
            if last_cal.feasible and last_cal.p_tx_dbm is not None:
                st.success(
                    f"Viável! **P_tx = {last_cal.p_tx_dbm:.3f} dBm** "
                    f"(folga de **{last_cal.margin_to_p_max_db:.2f} dB** até 30 dBm) | "
                    f"Outage = **{last_cal.outage_rate_pct:.2f}%** | "
                    f"Outage @ 30 dBm = {last_cal.outage_at_p_max_pct:.2f}% | "
                    f"{last_cal.coarse_evals}c+{last_cal.fine_evals}f evals ({last_cal.elapsed_s:.1f} s)"
                )
                if st.button("Aplicar P_tx calibrado no formulário", key="dyn_apply_cal_btn"):
                    st.session_state["_dyn_pending_ptx"] = float(last_cal.p_tx_dbm)
                    st.rerun()
            else:
                st.error(
                    f"Inviável até 30 dBm: outage @ 30 dBm = **{last_cal.outage_at_p_max_pct:.2f}%** "
                    f"(alvo: {last_cal.target_outage_pct:g}% ± {last_cal.tol_pp:g} pp; "
                    f"motivo: `{last_cal.reason}`; {last_cal.elapsed_s:.1f} s)."
                )

    # ------------------------------------------------------------------
    # 4. Estado vazio ou visualização completa do resultado atual
    # ------------------------------------------------------------------
    if cur_res is None or cur_res.t_s is None or cur_res.kpis is None:
        hint = (
            f" ou abra um dos **{len(avail_default)}** arquivo(s) já salvos em `{DEFAULT_DATASET_DIR}`."
            if avail_default
            else "."
        )
        st.info(
            f"Nenhuma simulação dinâmica carregada ainda. Clique em **▶ Rodar Simulação Dinâmica** acima{hint}"
        )
        return

    src_label = st.session_state.get("dyn_result_source", "Em memória")
    run_id = int(st.session_state.get("dyn_result_run_id", 0))
    rcfg = cur_res.config
    sk = cur_res.summary_kpis
    r_ant_txt = "Omni" if rcfg.antenna_model == "omni" else f"SMB {rcfg.L}×{rcfg.J}"

    st.markdown("---")
    st.caption(
        f"**Resultado ativo:** {r_ant_txt} | `M={rcfg.M}, K={rcfg.K}` | "
        f"`v={rcfg.velocity_kmh:g} km/h` | `P_tx={rcfg.p_fixed_dbm:.3f} dBm` | "
        f"`t_sim={rcfg.t_sim_s:g} s` (warm-up `{rcfg.warmup_s:g} s`) | "
        f"`seed={rcfg.seed}` — *{src_label}*"
    )

    # Cards de KPIs pós-warm-up
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Outage pós-warm-up", f"{sk['outage_rate_pct']:.2f}%")
    p10_s = sk.get("p10_sinr_db")
    p50_s = sk.get("p50_sinr_db")
    sinr_sub = f"P10={p10_s:.1f} | P50={p50_s:.1f} dB" if p10_s is not None and p50_s is not None else None
    k2.metric("SINR média", f"{sk['mean_sinr_db']:+.2f} dB", delta=sinr_sub, delta_color="off")
    k3.metric(
        "SE média",
        f"{sk['mean_se_bps_hz']:.2f} bit/s/Hz",
        delta=f"Soma: {sk['mean_sum_capacity_mbps']:.0f} Mbps",
        delta_color="off",
    )
    k4.metric(
        "Eficiência Energética",
        f"{sk['energy_efficiency_mbit_j']:.1f} Mbit/J",
        delta=f"{sk['energy_efficiency_bits_j']:.2e} bits/J",
        delta_color="off",
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "HO / UE / min",
        f"{sk['ho_per_ue_per_min']:.2f}",
        delta=f"{sk['ho_triggered_total']} ped. / {sk['ho_completed_total']} concl.",
        delta_color="off",
    )
    m2.metric(
        "Ping-pong (% HO)",
        f"{sk['ping_pong_rate_pct']:.2f}%",
        delta=f"{sk['ping_pong_total']} eventos",
        delta_color="off",
    )
    beam_diff = sk["beam_triggered_total"] - sk["beam_switch_total"]
    m3.metric(
        "Beam sw. / UE / min",
        f"{sk['beam_switch_per_ue_per_min']:.2f}",
        delta=f"{sk['beam_triggered_total']} ped. / {sk['beam_switch_total']} concl. (dif. {beam_diff})",
        delta_color="off",
    )
    m4.metric(
        "Sinalização total",
        f"{sk['signaling_completed_total']}",
        delta=f"{sk['signaling_triggered_total']} pedidas | RLF={sk['rlf_total']}",
        delta_color="off",
    )

    # Controles compartilhados de visualização (UE em destaque + janela temporal)
    t_min_avail = float(cur_res.t_s[0])
    t_max_avail = float(cur_res.t_s[-1])
    best_ue_auto = _pick_active_ue(cur_res)

    vc1, vc2 = st.columns([1.2, 2.8])
    ue_options = list(range(rcfg.K))
    selected_ue = vc1.selectbox(
        "UE em destaque (Filme + Raio-X)",
        options=ue_options,
        index=best_ue_auto,
        format_func=lambda u: f"UE {u} ⭐ (mais ativo)" if u == best_ue_auto else f"UE {u}",
        key=f"dyn_sel_ue_{run_id}",
    )

    if t_max_avail > t_min_avail + 1e-6:
        def_start = rcfg.warmup_s if (t_max_avail - rcfg.warmup_s) >= 2.0 else t_min_avail
        def_start_c = max(t_min_avail, min(t_max_avail, float(def_start)))
        def_end_c = max(def_start_c, min(t_max_avail, def_start_c + 30.0))
        step_slider = max(0.01, round((t_max_avail - t_min_avail) / 300.0, 2))
        t_win = vc2.slider(
            "Janela temporal [t_início, t_fim] (s)",
            min_value=t_min_avail,
            max_value=t_max_avail,
            value=(def_start_c, def_end_c),
            step=step_slider,
            key=f"dyn_twin_{run_id}",
        )
    else:
        t_win = (t_min_avail, t_max_avail)
        vc2.caption(f"Instante único disponível: `{t_min_avail:.2f} s`.")

    # ------------------------------------------------------------------
    # 5. Sub-abas internas de visualização
    # ------------------------------------------------------------------
    sub_movie, sub_traj, sub_sys, sub_xray, sub_events = st.tabs(
        [
            "🎬 Filme Acelerado",
            "🗺️ Trajetórias (todos os UEs)",
            "📊 Resumo Global & CDFs",
            "🔍 Raio-X do UE",
            "📋 Eventos",
        ]
    )

    with sub_movie:
        mc1, mc2, mc3 = st.columns([1.1, 1.3, 1.6])
        show_trails = mc1.checkbox("Mostrar rastros", value=True, key="dyn_show_trails")
        show_beam = mc2.checkbox(
            f"Feixe SMB do UE {selected_ue}",
            value=(rcfg.antenna_model == "smb"),
            disabled=(rcfg.antenna_model != "smb"),
            key="dyn_show_beam",
        )
        trail_s = mc3.slider(
            "Tamanho do rastro (s)",
            min_value=0.5,
            max_value=10.0,
            value=2.5,
            step=0.5,
            disabled=not show_trails,
            key="dyn_trail_s",
        )
        fig_anim, n_frames, eff_dt = build_dynamic_animation_figure(
            cur_res,
            highlight_ue=int(selected_ue),
            t_window=t_win,
            show_trails=bool(show_trails),
            trail_s=float(trail_s),
            show_highlight_beam=bool(show_beam),
            target_step_s=0.1,
            max_frames=MAX_ANIM_FRAMES,
        )
        st.caption(
            f"Exibindo **{n_frames} quadros** (1 a cada `{eff_dt:.2f} s`, teto de {MAX_ANIM_FRAMES}) "
            f"na janela `[{t_win[0]:.1f}, {t_win[1]:.1f}] s` — física simulada em `dt = {rcfg.dt_s * 1000:g} ms`. "
            "Use **▶ 1× / ⏩ 3× / ⏭ 8×** ou arraste o slider abaixo do mapa."
        )
        st.plotly_chart(fig_anim, width="stretch", key=f"dyn_anim_plot_{run_id}")

    with sub_traj:
        fig_traj = build_all_trajectories_figure(
            cur_res,
            highlight_ue=int(selected_ue),
            t_window=t_win,
        )
        st.plotly_chart(fig_traj, width="stretch", key=f"dyn_traj_plot_{run_id}")

    with sub_sys:
        win_ma = st.slider(
            "Janela da média móvel temporal (s)",
            min_value=0.1,
            max_value=10.0,
            value=min(1.0, max(0.1, float(rcfg.t_sim_s) * 0.2)),
            step=0.1,
            key=f"dyn_ma_win_{run_id}",
        )
        fig_sys = plot_system_summary(cur_res, window_s=float(win_ma))
        try:
            st.pyplot(fig_sys, width="stretch")
        finally:
            plt.close(fig_sys)

    with sub_xray:
        fig_xr = plot_ue_xray(cur_res, ue_idx=int(selected_ue), t_window=t_win)
        try:
            st.pyplot(fig_xr, width="stretch")
        finally:
            plt.close(fig_xr)

    with sub_events:
        ec1, ec2, ec3 = st.columns([2.5, 1.0, 1.0])
        ev_sel = ec1.multiselect(
            "Tipos de evento (7 colunas de EVENT_COLUMNS)",
            options=list(EVENT_COLUMNS),
            default=list(_DEFAULT_TABLE_EVENTS),
            format_func=lambda k: f"{_EVENT_LABELS.get(k, k)} ({k})",
            key="dyn_ev_filter",
        )
        ue_opt_tbl = ["Todos"] + [f"UE {k}" for k in range(rcfg.K)]
        ue_tbl_choice = ec2.selectbox("Filtrar UE", options=ue_opt_tbl, index=0, key=f"dyn_ev_ue_{run_id}")
        only_win = ec3.checkbox("Apenas janela ativa", value=True, key="dyn_ev_only_win")

        ue_flt = None if ue_tbl_choice == "Todos" else int(ue_tbl_choice.split()[1])
        df_ev, tot_ev = build_events_dataframe(
            cur_res,
            selected_events=list(ev_sel),
            ue_filter=ue_flt,
            t_window=(t_win if only_win else None),
            max_rows=MAX_EVENT_ROWS,
        )
        if tot_ev == 0:
            st.info("Nenhum evento encontrado com os filtros selecionados.")
        else:
            if tot_ev > MAX_EVENT_ROWS:
                st.caption(
                    f"Mostrando os primeiros **{MAX_EVENT_ROWS:,}** de **{tot_ev:,}** eventos "
                    "(ajuste a janela, o UE ou desmarque `outage` para refinar)."
                )
            else:
                st.caption(f"Total encontrado: **{tot_ev:,}** evento(s).")
            st.dataframe(df_ev, width="stretch", hide_index=True)

    # Exibe metadados extras do JSON quando carregado de disco
    loaded_meta = st.session_state.get("dyn_loaded_meta")
    if isinstance(loaded_meta, dict):
        with st.expander("🧾 Metadados do `.json` carregado", expanded=False):
            st.json(
                {
                    "schema_version": loaded_meta.get("schema_version"),
                    "saved_at_utc": loaded_meta.get("saved_at_utc"),
                    "git_commit": loaded_meta.get("git_commit"),
                    "rssi_representation": loaded_meta.get("rssi_representation"),
                    "shapes": loaded_meta.get("shapes"),
                }
            )
