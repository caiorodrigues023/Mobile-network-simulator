"""
Script pronto para rodar o simulador dinâmico passo a passo (Passos 1–3).

Como usar no terminal (na pasta raiz do projeto):
    venv/bin/python run_dynamic_demo.py

Exemplos trocando parâmetros sem editar o arquivo:
    venv/bin/python run_dynamic_demo.py --t-sim 10 --velocity 120
    venv/bin/python run_dynamic_demo.py --antenna omni --p-tx 30
    venv/bin/python run_dynamic_demo.py --calibrate
    venv/bin/python run_dynamic_demo.py --show

Se preferir, edite diretamente as variáveis da seção "PARÂMETROS PADRÃO"
abaixo e clique no botão ▶ (Run) da IDE com o interpretador `venv`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# ===========================================================================
# PARÂMETROS PADRÃO (edite à vontade — padrão = Opção 4 calibrada, 30 s)
# ===========================================================================
M = 16  # Número de torres / APs (quadrado perfeito: 4, 9, 16, 25...)
K = 16  # Número de celulares / UEs
AREA_M = 1000.0  # Tamanho do mapa quadrado em metros (1000 x 1000 m)

ANTENNA_MODEL = "smb"  # "smb" (múltiplos feixes) ou "omni" (1 feixe)
L = 32  # Número de antenas por AP (usado no SMB)
J = 64  # Número de feixes por AP (usado no SMB)
P_TX_DBM = 23.125  # Potência fixa dos UEs em dBm (calibrada p/ ~10% de outage)

VELOCITY_KMH = 50.0  # Velocidade dos celulares (ex.: 3, 50 ou 120 km/h)
DT_S = 0.01  # Passo de tempo em segundos (0.01 s = 10 ms)
T_SIM_S = 30.0  # Duração do "filme" em segundos (use 300.0 para 5 minutos)
WARMUP_S = 5.0  # Segundos iniciais ignorados nas médias (aquecimento)
SEED = 42  # Semente aleatória (mesma seed = mesmo resultado)

# Regras de medição e troca de antena (handover evento A3)
EST_NOISE_STD_DB = 0.0  # Ruído na leitura do sinal (dB)
L3_ALPHA = 0.2  # Suavização do filtro L3 (1.0 desliga o filtro)
HYSTERESIS_DB = 3.0  # Margem mínima (dB) para pedir handover
TTT_MS = 80.0  # Tempo de confirmação do handover (ms)
HO_LAG_MS = 100.0  # Atraso real de sinalização do handover/feixe (ms)
BEAM_HYSTERESIS_DB = 1.0  # Margem mínima (dB) para trocar feixe no mesmo AP

# Saídas e visualização
SAVE_DATASET = True  # True salva .npz (compactado) + .json
TOP_N_NEIGHBORS = 4  # Quantos APs vizinhos extrair nas features da IA
UE_XRAY_IDX: int | None = None  # None escolhe um UE ativo; ou use 0, 1, ..., K-1
XRAY_WINDOW_S: tuple[float, float] | None = (5.0, 20.0)  # Janela do Raio-X (s) ou None
OUTPUT_DIR = Path("outputs/dynamic_demo")  # Pasta dos arquivos gerados (ignorada no Git)
SHOW_PLOTS = False  # True abre as janelas dos gráficos na tela


def _ensure_src_on_path() -> None:
    """Garante importação de `simulator` mesmo sem definir `PYTHONPATH=src`."""
    src_dir = Path(__file__).resolve().parent / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa uma simulação dinâmica, salva .npz/.json e gera gráficos."
    )
    parser.add_argument("--M", type=int, default=M, help="Número de APs (padrão: %(default)s)")
    parser.add_argument("--K", type=int, default=K, help="Número de UEs (padrão: %(default)s)")
    parser.add_argument(
        "--antenna",
        choices=("omni", "smb"),
        default=ANTENNA_MODEL,
        help="Modelo de antena (padrão: %(default)s)",
    )
    parser.add_argument("--L", type=int, default=L, help="Antenas MIMO no SMB")
    parser.add_argument("--J", type=int, default=J, help="Feixes no SMB")
    parser.add_argument(
        "--p-tx",
        type=float,
        default=P_TX_DBM,
        help="Potência fixa TX em dBm (padrão: %(default)s)",
    )
    parser.add_argument(
        "--velocity",
        type=float,
        default=VELOCITY_KMH,
        help="Velocidade dos UEs em km/h (padrão: %(default)s)",
    )
    parser.add_argument(
        "--t-sim",
        type=float,
        default=T_SIM_S,
        help="Duração total da simulação em segundos (padrão: %(default)s)",
    )
    parser.add_argument(
        "--warmup",
        type=float,
        default=WARMUP_S,
        help="Tempo inicial de warm-up em segundos (padrão: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Seed aleatória")
    parser.add_argument(
        "--ue",
        type=int,
        default=UE_XRAY_IDX,
        help="Índice do UE para o gráfico Raio-X (padrão: escolha automática)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Pasta de saída para .npz, .json e .png (padrão: %(default)s)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Não salva o arquivo .npz/.json (gera apenas resumo e gráficos)",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Calibra automaticamente P_tx para ~10%% de outage antes de simular",
    )
    parser.add_argument(
        "--target-outage",
        type=float,
        default=10.0,
        help="Alvo de outage (%%) usado com --calibrate (padrão: %(default)s)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=SHOW_PLOTS,
        help="Abre os gráficos na tela além de salvar em PNG",
    )
    return parser.parse_args()


def _pick_interesting_ue(res, t_window: tuple[float, float] | None) -> int:
    """Escolhe um UE com boa mistura de handover, ping-pong e outage na janela."""
    import numpy as np

    if t_window is not None:
        sel = (res.t_s >= t_window[0] - 1e-9) & (res.t_s <= t_window[1] + 1e-9)
        if not np.any(sel):
            sel = np.ones_like(res.t_s, dtype=bool)
    else:
        sel = np.ones_like(res.t_s, dtype=bool)

    ho = np.sum(res.events[sel, :, 2], axis=0)
    pp = np.sum(res.events[sel, :, 5], axis=0)
    out = np.sum(res.events[sel, :, 0], axis=0)
    scores = ho + 2 * pp + (out > 10).astype(int) * 3
    return int(np.argmax(scores))


def main() -> None:
    args = _parse_args()
    _ensure_src_on_path()

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from simulator import (
        DynamicSimConfig,
        calibrate_fixed_power,
        extract_top_n_features,
        plot_system_summary,
        plot_ue_xray,
        run_dynamic_simulation,
        save_run_npz,
    )

    warmup_s = min(args.warmup, max(0.0, args.t_sim - DT_S))
    p_tx_dbm = float(args.p_tx)

    cfg = DynamicSimConfig(
        M=args.M,
        K=args.K,
        area_m=AREA_M,
        dt_s=DT_S,
        t_sim_s=args.t_sim,
        warmup_s=warmup_s,
        velocity_kmh=args.velocity,
        antenna_model=args.antenna,
        L=args.L,
        J=args.J,
        p_fixed_dbm=p_tx_dbm,
        est_noise_std_db=EST_NOISE_STD_DB,
        l3_alpha=L3_ALPHA,
        hysteresis_db=HYSTERESIS_DB,
        ttt_ms=TTT_MS,
        ho_lag_ms=HO_LAG_MS,
        beam_hysteresis_db=BEAM_HYSTERESIS_DB,
        seed=args.seed,
        save_logs=True,
    )

    ant_txt = "Omni" if cfg.antenna_model == "omni" else f"SMB {cfg.L}x{cfg.J}"
    print("=" * 68)
    print(f"Simulação Dinâmica — {ant_txt} | M={cfg.M}, K={cfg.K}, v={cfg.velocity_kmh:g} km/h")
    print(f"Duração: {cfg.t_sim_s:g} s ({cfg.n_steps} passos de {cfg.dt_s * 1000:g} ms) | Warm-up: {cfg.warmup_s:g} s")
    print("=" * 68)

    if args.calibrate:
        coarse_t = max(warmup_s + DT_S, min(60.0, cfg.t_sim_s * 0.5))
        if coarse_t >= cfg.t_sim_s:
            coarse_t = None
        print(f"Calibrando P_tx para {args.target_outage:g}% ± 0,25 pp de outage...")
        cal = calibrate_fixed_power(
            cfg,
            target_outage_pct=args.target_outage,
            tol_pp=0.25,
            coarse_t_sim_s=coarse_t,
            fine_t_sim_s=cfg.t_sim_s,
            coarse_seeds=(cfg.seed,),
            fine_seeds=(cfg.seed,),
        )
        if cal.feasible and cal.p_tx_dbm is not None:
            p_tx_dbm = cal.p_tx_dbm
            cfg = DynamicSimConfig(**{**cfg.to_dict(), "p_fixed_dbm": p_tx_dbm})
            print(
                f"  -> Calibrado! P_tx = {p_tx_dbm:.3f} dBm "
                f"(folga de {cal.margin_to_p_max_db:.2f} dB até 30 dBm, "
                f"outage = {cal.outage_rate_pct:.2f}%, {cal.elapsed_s:.1f} s)"
            )
        else:
            p_tx_dbm = 30.0
            cfg = DynamicSimConfig(**{**cfg.to_dict(), "p_fixed_dbm": p_tx_dbm})
            print(
                f"  -> INVIÁVEL até 30 dBm (outage @ 30 dBm = {cal.outage_at_p_max_pct:.2f}%). "
                "Rodando com P_tx = 30.0 dBm para diagnóstico."
            )

    print(f"Rodando simulação com P_tx = {cfg.p_fixed_dbm:.3f} dBm (seed={cfg.seed})...")
    t0 = time.perf_counter()
    res = run_dynamic_simulation(cfg)
    elapsed_sim = time.perf_counter() - t0

    sk = res.summary_kpis
    beam_cancel = sk["beam_triggered_total"] - sk["beam_switch_total"]
    print(f"\nConcluído em {elapsed_sim:.2f} s! Resumo pós-warm-up ({sk['eval_duration_s']:g} s úteis):")
    print(f"  Outage                    : {sk['outage_rate_pct']:.2f}%")
    print(
        f"  SINR média / P10 / P50    : {sk['mean_sinr_db']:.2f} / "
        f"{sk['p10_sinr_db']:.2f} / {sk['p50_sinr_db']:.2f} dB"
    )
    print(
        f"  SE média / Capac. soma    : {sk['mean_se_bps_hz']:.2f} bit/s/Hz | "
        f"{sk['mean_sum_capacity_mbps']:.1f} Mbps"
    )
    print(
        f"  Eficiência Energética (EE): {sk['energy_efficiency_bits_j']:.3e} bits/J "
        f"({sk['energy_efficiency_mbit_j']:.1f} Mbit/J)"
    )
    print(
        f"  Handovers (ped./concl.)   : {sk['ho_triggered_total']} / {sk['ho_completed_total']} "
        f"({sk['ho_per_ue_per_min']:.2f} HO/UE/min)"
    )
    print(
        f"  Ping-pong                 : {sk['ping_pong_total']} "
        f"({sk['ping_pong_rate_pct']:.2f}% dos HOs)"
    )
    print(
        f"  Beam switch (ped./concl.) : {sk['beam_triggered_total']} / {sk['beam_switch_total']} "
        f"({sk['beam_switch_per_ue_per_min']:.2f}/UE/min; dif.={beam_cancel})"
    )
    print(
        f"  Sinalização total         : {sk['signaling_triggered_total']} pedidas / "
        f"{sk['signaling_completed_total']} concluídas"
    )

    feats = extract_top_n_features(res, top_n=TOP_N_NEIGHBORS)
    print("\nTensores prontos para a rede neural (sem ue_id):")
    print(f"  features (T, K, F)        : {feats['features'].shape} ({feats['features'].dtype})")
    print(f"  serv_beams_rssi           : {feats['serv_beams_rssi'].shape}")
    print(f"  labels_expert_ap          : {feats['labels_expert_ap'].shape}")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = (
        f"{cfg.antenna_model}_M{cfg.M}_K{cfg.K}"
        + (f"_L{cfg.L}_J{cfg.J}" if cfg.antenna_model == "smb" else "")
        + f"_v{int(round(cfg.velocity_kmh))}_{int(round(cfg.t_sim_s))}s_seed{cfg.seed}"
    )

    print("\nArquivos salvos:")
    if SAVE_DATASET and not args.no_save:
        t1 = time.perf_counter()
        npz_path, json_path = save_run_npz(res, out_dir / tag, compressed=True)
        dt_save = time.perf_counter() - t1
        print(f"  Dataset (.npz) : {npz_path} ({npz_path.stat().st_size / (1024**2):.2f} MB em {dt_save:.2f} s)")
        print(f"  Metadados      : {json_path} ({json_path.stat().st_size / 1024:.1f} KB)")

    # Ajusta janela do Raio-X caso t_sim seja menor que XRAY_WINDOW_S
    if XRAY_WINDOW_S is not None and cfg.t_sim_s > XRAY_WINDOW_S[0]:
        t_win: tuple[float, float] | None = (XRAY_WINDOW_S[0], min(XRAY_WINDOW_S[1], cfg.t_sim_s))
    else:
        t_win = None

    ue_idx = args.ue if args.ue is not None else _pick_interesting_ue(res, t_win)
    xray_path = out_dir / f"{tag}_ue{ue_idx}_xray.png"
    summary_path = out_dir / f"{tag}_resumo_sistema.png"

    fig_xray = plot_ue_xray(res, ue_idx=ue_idx, t_window=t_win)
    fig_xray.savefig(xray_path, dpi=130)
    print(f"  Raio-X (UE {ue_idx:<2d}) : {xray_path}")

    fig_summary = plot_system_summary(res, window_s=1.0)
    fig_summary.savefig(summary_path, dpi=130)
    print(f"  Resumo global  : {summary_path}")

    if args.show:
        plt.show()
    plt.close(fig_xray)
    plt.close(fig_summary)


if __name__ == "__main__":
    main()
