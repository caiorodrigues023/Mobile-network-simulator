# ---------------------------------------------------------------------------
# dynamic_plots.py — Visualização diagnóstica de simulações dinâmicas (R7)
# ---------------------------------------------------------------------------

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import ScalarFormatter

from .dataset_io import load_run_npz
from .dynamic_sim import DynamicSimResult, compute_instantaneous_ee_bits_j


def _ensure_loaded_run(run: DynamicSimResult | str | Path) -> DynamicSimResult:
    res = load_run_npz(run) if isinstance(run, (str, Path)) else run
    if (
        res.t_s is None
        or res.states_rssi_ap is None
        or res.states_serv_rssi is None
        or res.states_idx is None
        or res.kpis is None
        or res.events is None
    ):
        raise ValueError(
            "DynamicSimResult não contém logs temporais; execute com save_logs=True."
        )
    return res


def _empirical_cdf(values: np.ndarray, *, max_points: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Calcula a CDF empírica (filtrando valores não finitos, com subamostragem opcional)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    arr.sort()
    y = np.arange(1, n + 1, dtype=np.float64) / float(n)
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=np.intp)
        return arr[idx], y[idx]
    return arr, y


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Média móvel centrada/causal com tratamento seguro de bordas."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or window <= 1:
        return arr.copy()
    w = min(int(window), arr.size)
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    out = np.empty_like(arr)
    for_head = np.arange(1, w, dtype=np.float64)
    out[: w - 1] = csum[1:w] / for_head
    out[w - 1 :] = (csum[w:] - csum[:-w]) / float(w)
    return out


def _shade_boolean_runs(
    ax: plt.Axes,
    t: np.ndarray,
    flag: np.ndarray,
    dt_fallback: float,
    **span_kwargs,
) -> None:
    """Destaca intervalos contíguos onde ``flag`` é verdadeiro usando ``axvspan``."""
    idx = np.flatnonzero(flag)
    if idx.size == 0:
        return
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.insert(idx[breaks + 1], 0, idx[0])
    ends = np.append(idx[breaks], idx[-1])
    labeled = False
    label = span_kwargs.pop("label", None)
    for s, e in zip(starts, ends):
        t0 = float(t[s])
        t1 = float(t[e + 1]) if (e + 1) < t.size else float(t[e] + dt_fallback)
        ax.axvspan(t0, t1, label=(label if not labeled else None), **span_kwargs)
        labeled = True


def plot_ue_xray(
    run: DynamicSimResult | str | Path,
    ue_idx: int,
    t_window: Optional[tuple[float, float]] = None,
    *,
    top_neighbors: int = 3,
    figsize: tuple[float, float] = (14.5, 9.5),
) -> Figure:
    """
    Gera o gráfico "Raio-X" de um único UE em 4 painéis sincronizados (função pura):

    1. **Trajetória 2D** no grid ``[0, area_m]²`` com APs e marcadores de
       ``ho_completed``, ``ping_pong`` e ``outage``.
    2. **RSSI (dBm)** do AP servidor (instantâneo e L3) + Top-3 vizinhos na janela.
    3. **SINR real (dB)** com limiar de outage e marcadores verticais de
       ``ho_triggered``, ``ho_completed``, ``beam_triggered`` e ``beam_switch``.
    4. **Ganho de beamforming efetivo (dB)** e **potência TX (dBm)**.

    Não chama ``plt.show()``; retorna a :class:`matplotlib.figure.Figure`.
    """
    res = _ensure_loaded_run(run)
    cfg = res.config
    assert res.t_s is not None
    assert res.states_rssi_ap is not None
    assert res.states_serv_rssi is not None
    assert res.states_idx is not None
    assert res.kpis is not None
    assert res.events is not None

    ue_idx = int(ue_idx)
    if not (0 <= ue_idx < cfg.K):
        raise ValueError(f"ue_idx deve estar em [0, {cfg.K - 1}], recebido {ue_idx}")

    t_all = res.t_s.astype(np.float64)
    if t_window is not None:
        t_lo, t_hi = float(t_window[0]), float(t_window[1])
        if t_hi < t_lo:
            raise ValueError(f"t_window inválido: {t_window!r}")
        sel = (t_all >= t_lo - 1e-9) & (t_all <= t_hi + 1e-9)
        if not np.any(sel):
            raise ValueError(
                f"Nenhum instante encontrado em t_window={t_window!r} "
                f"(intervalo disponível: [{t_all[0]:.3f}, {t_all[-1]:.3f}] s)."
            )
    else:
        sel = np.ones(t_all.shape[0], dtype=bool)

    t = t_all[sel]
    dt_step = float(np.median(np.diff(t))) if t.size > 1 else float(cfg.dt_s * cfg.log_stride)

    x_m = res.kpis[sel, ue_idx, 0].astype(np.float64)
    y_m = res.kpis[sel, ue_idx, 1].astype(np.float64)
    sinr_db = res.kpis[sel, ue_idx, 5].astype(np.float64)
    p_tx_dbm = res.kpis[sel, ue_idx, 7].astype(np.float64)
    beam_gain_db = res.kpis[sel, ue_idx, 8].astype(np.float64)

    rssi_inst_serv = res.states_serv_rssi[sel, ue_idx, 0].astype(np.float64)
    rssi_l3_serv = res.states_serv_rssi[sel, ue_idx, 1].astype(np.float64)
    rssi_ap = res.states_rssi_ap[sel, ue_idx, :].astype(np.float64)  # (T_w, M)
    serv_ap = res.states_idx[sel, ue_idx, 0]

    ev = res.events[sel, ue_idx, :]
    outage_ev = ev[:, 0].astype(bool)
    ho_trig_ev = ev[:, 1].astype(bool)
    ho_comp_ev = ev[:, 2].astype(bool)
    beam_trig_ev = ev[:, 3].astype(bool)
    beam_sw_ev = ev[:, 4].astype(bool)
    pp_ev = ev[:, 5].astype(bool)

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = GridSpec(3, 2, width_ratios=[1.05, 1.45], figure=fig)

    # --- Painel 1: Trajetória 2D ---
    ax_traj = fig.add_subplot(gs[:, 0])
    ax_traj.scatter(
        res.ap_xy[:, 0],
        res.ap_xy[:, 1],
        marker="^",
        s=75,
        color="#1f4e79",
        zorder=4,
        label="APs",
    )
    for m_idx in range(cfg.M):
        ax_traj.annotate(
            f"{m_idx}",
            (res.ap_xy[m_idx, 0], res.ap_xy[m_idx, 1]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
            color="#1f4e79",
        )
    ax_traj.plot(x_m, y_m, color="#2b8cbe", linewidth=1.3, alpha=0.85, label="Trajetória")
    ax_traj.scatter(x_m[0], y_m[0], s=55, color="#2ca02c", zorder=5, label="Início")
    ax_traj.scatter(x_m[-1], y_m[-1], s=55, color="#111111", marker="s", zorder=5, label="Fim")

    if np.any(outage_ev):
        ax_traj.scatter(
            x_m[outage_ev],
            y_m[outage_ev],
            s=10,
            color="#d62728",
            alpha=0.45,
            zorder=3,
            label=f"Outage ({int(np.sum(outage_ev))})",
        )
    if np.any(ho_comp_ev):
        ax_traj.scatter(
            x_m[ho_comp_ev],
            y_m[ho_comp_ev],
            s=48,
            marker="D",
            color="#ff7f0e",
            edgecolors="black",
            linewidths=0.5,
            zorder=6,
            label=f"HO ({int(np.sum(ho_comp_ev))})",
        )
    if np.any(pp_ev):
        ax_traj.scatter(
            x_m[pp_ev],
            y_m[pp_ev],
            s=75,
            marker="X",
            color="#9467bd",
            edgecolors="white",
            linewidths=0.4,
            zorder=7,
            label=f"Ping-pong ({int(np.sum(pp_ev))})",
        )

    ax_traj.set_xlim(0.0, cfg.area_m)
    ax_traj.set_ylim(0.0, cfg.area_m)
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.set_xlabel("x (m)")
    ax_traj.set_ylabel("y (m)")
    ax_traj.set_title("1. Trajetória 2D e eventos")
    ax_traj.grid(True, linestyle=":", alpha=0.5)
    ax_traj.legend(loc="upper right", fontsize=7.5, framealpha=0.85)

    # --- Painel 2: RSSI servidor + Top-N vizinhos ---
    ax_rssi = fig.add_subplot(gs[0, 1])
    if cfg.l3_alpha < 1.0:
        ax_rssi.plot(
            t,
            rssi_inst_serv,
            color="#9ecae1",
            linewidth=0.7,
            alpha=0.75,
            label="Servidor (bruto)",
        )
    serv_tag = "L3" if cfg.l3_alpha < 1.0 else "bruto"
    ax_rssi.plot(
        t,
        rssi_l3_serv,
        color="#08519c",
        linewidth=1.5,
        label=f"Servidor ({serv_tag})",
    )

    n_nb = min(max(0, int(top_neighbors)), max(0, cfg.M - 1))
    if n_nb > 0:
        # Escolhe os APs com maior RSSI médio nos instantes em que atuam como vizinhos
        nb_scores = np.full(cfg.M, -np.inf, dtype=np.float64)
        for m_idx in range(cfg.M):
            non_serv = serv_ap != m_idx
            if np.any(non_serv):
                nb_scores[m_idx] = float(np.mean(rssi_ap[non_serv, m_idx]))
        chosen = [int(m) for m in np.argsort(-nb_scores)[:n_nb] if np.isfinite(nb_scores[m])]
        nb_colors = ("#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2")
        for i, m_idx in enumerate(chosen):
            ax_rssi.plot(
                t,
                rssi_ap[:, m_idx],
                color=nb_colors[i % len(nb_colors)],
                linewidth=1.0,
                linestyle="--",
                alpha=0.85,
                label=f"AP {m_idx} ({serv_tag})",
            )

    ax_rssi.set_ylabel("RSSI (dBm)")
    ax_rssi.set_title(f"2. RSSI do AP servidor e Top-{n_nb} vizinhos")
    ax_rssi.grid(True, linestyle=":", alpha=0.5)
    ax_rssi.legend(loc="lower right", fontsize=7.5, ncol=2, framealpha=0.85)

    # --- Painel 3: SINR real + limiar + marcadores de eventos ---
    ax_sinr = fig.add_subplot(gs[1, 1], sharex=ax_rssi)
    _shade_boolean_runs(
        ax_sinr,
        t,
        outage_ev,
        dt_step,
        color="#d62728",
        alpha=0.16,
        label="Outage",
    )
    ax_sinr.plot(t, sinr_db, color="#1b7837", linewidth=1.1, label="SINR real")
    ax_sinr.axhline(
        cfg.outage_sinr_db,
        color="#d62728",
        linestyle="--",
        linewidth=1.1,
        label=f"Limiar ({cfg.outage_sinr_db:.1f} dB)",
    )

    event_lines: list[tuple[np.ndarray, str, str, str]] = [
        (ho_trig_ev, "#ff7f0e", ":", "HO trig."),
        (ho_comp_ev, "#d95f02", "-", "HO compl."),
    ]
    if cfg.j_eff > 1:
        event_lines.extend(
            [
                (beam_trig_ev, "#7570b3", ":", "Beam trig."),
                (beam_sw_ev, "#6a3d9a", "--", "Beam sw."),
            ]
        )
    for mask_ev, color, ls, lbl in event_lines:
        ts_ev = t[mask_ev]
        if ts_ev.size > 0:
            for k_i, tv in enumerate(ts_ev):
                ax_sinr.axvline(
                    float(tv),
                    color=color,
                    linestyle=ls,
                    linewidth=0.85,
                    alpha=0.75,
                    label=(f"{lbl} ({ts_ev.size})" if k_i == 0 else None),
                )

    ax_sinr.set_ylabel("SINR (dB)")
    ax_sinr.set_title("3. SINR instantânea e eventos de sinalização")
    ax_sinr.grid(True, linestyle=":", alpha=0.5)
    ax_sinr.legend(loc="lower right", fontsize=7.2, ncol=3, framealpha=0.85)

    # --- Painel 4: Ganho de beamforming e potência TX ---
    ax_rf = fig.add_subplot(gs[2, 1], sharex=ax_rssi)
    l_gain = ax_rf.plot(
        t,
        beam_gain_db,
        color="#1f77b4",
        linewidth=1.2,
        label="Ganho de feixe (dB)",
    )
    ax_rf.set_ylabel("Ganho antena (dB)", color="#1f77b4")
    ax_rf.tick_params(axis="y", labelcolor="#1f77b4")
    ax_rf.set_xlabel("Tempo (s)")
    ax_rf.set_title("4. Ganho de beamforming efetivo e potência TX")
    ax_rf.grid(True, linestyle=":", alpha=0.5)

    ax_pwr = ax_rf.twinx()
    finite_p = np.isfinite(p_tx_dbm)
    p_plot = np.where(finite_p, p_tx_dbm, np.nan)
    l_pwr = ax_pwr.plot(
        t,
        p_plot,
        color="#d62728",
        linewidth=1.1,
        linestyle="--",
        label="P_tx (dBm)",
    )
    ax_pwr.set_ylabel("Potência TX (dBm)", color="#d62728")
    ax_pwr.tick_params(axis="y", labelcolor="#d62728")
    if np.any(finite_p):
        p_min_v = float(np.nanmin(p_plot))
        p_max_v = float(np.nanmax(p_plot))
        if abs(p_max_v - p_min_v) < 0.5:
            ax_pwr.set_ylim(p_min_v - 2.0, p_max_v + 2.0)

    handles = l_gain + l_pwr
    labels = [h.get_label() for h in handles]
    ax_rf.legend(handles, labels, loc="lower right", fontsize=7.5, framealpha=0.85)

    ant_desc = "Omni" if cfg.antenna_model == "omni" else f"SMB {cfg.L}×{cfg.J}"
    out_pct_w = 100.0 * float(np.mean(outage_ev))
    fig.suptitle(
        f"Raio-X UE {ue_idx} — {ant_desc} | M={cfg.M}, K={cfg.K}, v={cfg.velocity_kmh:g} km/h | "
        f"janela [{t[0]:.2f}, {t[-1]:.2f}] s | Outage={out_pct_w:.1f}%, "
        f"HO={int(np.sum(ho_comp_ev))}, PP={int(np.sum(pp_ev))}",
        fontsize=11,
        fontweight="bold",
    )
    return fig


def plot_system_summary(
    run: DynamicSimResult | str | Path,
    *,
    window_s: float = 1.0,
    include_warmup: bool = False,
    figsize: tuple[float, float] = (15.0, 8.2),
) -> Figure:
    """
    Gera a Visão Global do sistema pós-warm-up (função pura, retorna ``Figure``):

    - **Linha superior (dinâmico-temporal):** SINR média (faixa P10–P90), taxa de
      outage (média móvel ``window_s``) e eventos de sinalização por janela.
    - **Linha inferior (CDFs empíricas):** SINR (dB), Eficiência Espectral
      (bit/s/Hz) e **Eficiência Energética (bits/Joule)** calculada via
      :func:`compute_instantaneous_ee_bits_j` com proteção ``p_tx_w > 0``.
    """
    if window_s <= 0.0:
        raise ValueError(f"window_s deve ser > 0, recebido {window_s}")

    res = _ensure_loaded_run(run)
    cfg = res.config
    assert res.t_s is not None
    assert res.kpis is not None
    assert res.events is not None

    t_all = res.t_s.astype(np.float64)
    if include_warmup:
        sel = np.ones(t_all.shape[0], dtype=bool)
    else:
        warmup_t = cfg.warmup_steps * cfg.dt_s
        sel = t_all >= (warmup_t - 1e-9)
        if not np.any(sel):
            sel = np.ones(t_all.shape[0], dtype=bool)

    t = t_all[sel]
    dt_log = float(np.median(np.diff(t))) if t.size > 1 else float(cfg.dt_s * cfg.log_stride)
    win_steps = max(1, int(round(window_s / max(dt_log, 1e-9))))

    sinr_mat = res.kpis[sel, :, 5].astype(np.float64)  # (T_e, K)
    se_mat = res.kpis[sel, :, 6].astype(np.float64)  # (T_e, K)
    ptx_mat = res.kpis[sel, :, 7].astype(np.float64)  # (T_e, K)
    ee_mat = compute_instantaneous_ee_bits_j(se_mat, ptx_mat, cfg.b_total_hz)  # (T_e, K)

    ev = res.events[sel, :, :]
    outage_t_pct = 100.0 * np.mean(ev[:, :, 0], axis=1, dtype=np.float64)
    ho_trig_t = np.sum(ev[:, :, 1], axis=1, dtype=np.float64)
    ho_comp_t = np.sum(ev[:, :, 2], axis=1, dtype=np.float64)
    beam_trig_t = np.sum(ev[:, :, 3], axis=1, dtype=np.float64)
    beam_sw_t = np.sum(ev[:, :, 4], axis=1, dtype=np.float64)
    pp_t = np.sum(ev[:, :, 5], axis=1, dtype=np.float64)

    sinr_mean_t = np.mean(sinr_mat, axis=1)
    sinr_p10_t = np.percentile(sinr_mat, 10, axis=1)
    sinr_p90_t = np.percentile(sinr_mat, 90, axis=1)

    fig, axes = plt.subplots(2, 3, figsize=figsize, constrained_layout=True)

    # --- (0, 0) SINR temporal ---
    ax = axes[0, 0]
    ax.fill_between(
        t,
        _moving_average(sinr_p10_t, win_steps),
        _moving_average(sinr_p90_t, win_steps),
        color="#a6bddb",
        alpha=0.45,
        label="Faixa P10–P90 (MM)",
    )
    ax.plot(
        t,
        _moving_average(sinr_mean_t, win_steps),
        color="#045a8d",
        linewidth=1.5,
        label=f"Média móvel ({window_s:g} s)",
    )
    ax.axhline(
        cfg.outage_sinr_db,
        color="#d62728",
        linestyle="--",
        linewidth=1.0,
        label=f"Outage ({cfg.outage_sinr_db:.0f} dB)",
    )
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("SINR (dB)")
    ax.set_title("SINR ao longo do tempo")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.5, framealpha=0.85)

    # --- (0, 1) Outage temporal ---
    ax = axes[0, 1]
    out_ma = _moving_average(outage_t_pct, win_steps)
    ax.plot(t, outage_t_pct, color="#fbb4ae", linewidth=0.5, alpha=0.5, label="Instantâneo")
    ax.plot(t, out_ma, color="#cb181d", linewidth=1.5, label=f"Média móvel ({window_s:g} s)")
    ax.axhline(10.0, color="#333333", linestyle="--", linewidth=1.0, label="Alvo 10%")
    mean_out = float(np.mean(outage_t_pct))
    ax.axhline(
        mean_out,
        color="#08519c",
        linestyle=":",
        linewidth=1.1,
        label=f"Média ({mean_out:.2f}%)",
    )
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Outage (%)")
    ax.set_ylim(bottom=0.0)
    ax.set_title("Taxa de outage ao longo do tempo")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.5, framealpha=0.85)

    # --- (0, 2) Eventos de sinalização ---
    ax = axes[0, 2]
    ax.plot(t, np.cumsum(ho_trig_t), color="#ff7f0e", linestyle=":", linewidth=1.3, label="HO trig.")
    ax.plot(t, np.cumsum(ho_comp_t), color="#d95f02", linewidth=1.5, label="HO compl.")
    ax.plot(t, np.cumsum(pp_t), color="#e7298a", linestyle="-.", linewidth=1.1, label="Ping-pong")
    if cfg.j_eff > 1:
        ax.plot(
            t,
            np.cumsum(beam_trig_t),
            color="#7570b3",
            linestyle=":",
            linewidth=1.2,
            label="Beam trig.",
        )
        ax.plot(
            t,
            np.cumsum(beam_sw_t),
            color="#54278f",
            linestyle="--",
            linewidth=1.3,
            label="Beam sw.",
        )
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Eventos acumulados")
    ax.set_ylim(bottom=0.0)
    ax.set_title("Sinalização acumulada (disparada vs. concluída)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.3, framealpha=0.85)

    # --- (1, 0) CDF de SINR ---
    ax = axes[1, 0]
    xs, ys = _empirical_cdf(sinr_mat)
    if xs.size > 0:
        ax.plot(xs, ys, color="#045a8d", linewidth=1.6, label="CDF empírica")
        p10_s = float(np.percentile(sinr_mat, 10))
        p50_s = float(np.percentile(sinr_mat, 50))
        ax.axvline(
            cfg.outage_sinr_db,
            color="#d62728",
            linestyle="--",
            linewidth=1.1,
            label=f"Limiar {cfg.outage_sinr_db:.0f} dB ({mean_out:.1f}%)",
        )
        ax.axvline(p50_s, color="#2ca02c", linestyle=":", linewidth=1.0, label=f"P50 = {p50_s:.1f} dB")
        ax.text(
            0.03,
            0.93,
            f"P10 = {p10_s:.1f} dB",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.8},
        )
    ax.set_xlabel("SINR (dB)")
    ax.set_ylabel("CDF")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("CDF — SINR")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.85)

    # --- (1, 1) CDF de Eficiência Espectral ---
    ax = axes[1, 1]
    xs, ys = _empirical_cdf(se_mat)
    if xs.size > 0:
        ax.plot(xs, ys, color="#1b7837", linewidth=1.6, label="CDF empírica")
        mean_se = float(np.mean(se_mat))
        p50_se = float(np.percentile(se_mat, 50))
        ax.axvline(
            mean_se,
            color="#08519c",
            linestyle="--",
            linewidth=1.0,
            label=f"Média = {mean_se:.2f}",
        )
        ax.axvline(
            p50_se,
            color="#ff7f0e",
            linestyle=":",
            linewidth=1.0,
            label=f"P50 = {p50_se:.2f}",
        )
    ax.set_xlabel("Eficiência Espectral (bit/s/Hz)")
    ax.set_ylabel("CDF")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("CDF — Eficiência Espectral (SE)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.85)

    # --- (1, 2) CDF de Eficiência Energética (bits/Joule) ---
    ax = axes[1, 2]
    xs, ys = _empirical_cdf(ee_mat)
    if xs.size > 0:
        ax.plot(xs, ys, color="#6a3d9a", linewidth=1.6, label="CDF empírica")
        p50_ee = float(np.percentile(ee_mat, 50))
        sys_ee = float(res.summary_kpis.get("energy_efficiency_bits_j", np.mean(ee_mat)))
        ax.axvline(
            sys_ee,
            color="#08519c",
            linestyle="--",
            linewidth=1.0,
            label=f"Sistema = {sys_ee:.2e} bits/J",
        )
        ax.axvline(
            p50_ee,
            color="#ff7f0e",
            linestyle=":",
            linewidth=1.0,
            label=f"P50 = {p50_ee:.2e} bits/J",
        )
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((-2, 3))
        ax.xaxis.set_major_formatter(fmt)
    ax.set_xlabel("Eficiência Energética (bits/J)")
    ax.set_ylabel("CDF")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("CDF — Eficiência Energética (EE)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.85)

    ant_desc = "Omni" if cfg.antenna_model == "omni" else f"SMB {cfg.L}×{cfg.J}"
    sk = res.summary_kpis
    ee_mbit = float(sk.get("energy_efficiency_mbit_j", 0.0))
    ho_rate = float(sk.get("ho_per_ue_per_min", 0.0))
    pp_pct = float(sk.get("ping_pong_rate_pct", 0.0))
    scope_txt = "tudo" if include_warmup else f"t ≥ {cfg.warmup_s:g} s"
    fig.suptitle(
        f"Resumo do Sistema ({scope_txt}) — {ant_desc} | M={cfg.M}, K={cfg.K}, "
        f"v={cfg.velocity_kmh:g} km/h, P_tx={cfg.p_fixed_dbm:.2f} dBm | "
        f"Outage={sk.get('outage_rate_pct', mean_out):.2f}% | "
        f"EE={ee_mbit:.1f} Mbit/J | HO={ho_rate:.1f}/UE/min (PP={pp_pct:.1f}%)",
        fontsize=11,
        fontweight="bold",
    )
    return fig
