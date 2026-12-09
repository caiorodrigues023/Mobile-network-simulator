# ---------------------------------------------------------------------------
# tests/test_app_streamlit.py — Testes E2E da Interface Web Streamlit + Plotly
# ---------------------------------------------------------------------------

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.components.charts import (
    build_snapshot_kpis_2x2_figure,
    build_snapshot_map_2d,
    build_snapshot_map_3d,
)
from app.tabs.tab_dynamic import (
    MAX_ANIM_FRAMES,
    build_dynamic_animation_figure,
    build_events_dataframe,
)
from simulator.runner import run_single_snapshot
from simulator.schemas import SimulationConfig

APP_FILE = str(Path(__file__).resolve().parents[1] / "app" / "main_app.py")


def test_plotly_snapshot_hover_rules_2d_and_3d() -> None:
    """
    Linhas de conexão, grade, lóbulos e heatmap devem usar hoverinfo='skip',
    enquanto os marcadores de UEs e APs devem carregar hovertemplate e customdata ricos.
    """
    cfg = SimulationConfig(M=9, K=6, seed=42)
    snap = run_single_snapshot(
        cfg,
        antenna_model="mrc",
        power_mode="dual_loop",
        include_heatmap=True,
        heatmap_metric="sinr",
        heatmap_res=16,
    )

    for fig in (
        build_snapshot_map_2d(
            snap, show_beams=True, show_links=True, show_heatmap=True, show_interference=True
        ),
        build_snapshot_map_3d(snap, show_beams=True, show_links=True, show_heatmap=True),
    ):
        ue_traces = []
        ap_traces = []
        for tr in fig.data:
            name = str(getattr(tr, "name", "") or "")
            if name in ("UEs Ativos", "UEs em Outage"):
                ue_traces.append(tr)
            elif name == "Access Points (APs)":
                ap_traces.append(tr)
            else:
                assert tr.hoverinfo == "skip", (
                    f"Trace auxiliar '{name}' ({tr.type}) deve usar hoverinfo='skip', "
                    f"mas usou {tr.hoverinfo!r}"
                )

        assert ue_traces, "Mapa deve conter ao menos um trace de UEs."
        assert len(ap_traces) == 1, "Mapa deve conter exatamente um trace de APs."

        ap_tr = ap_traces[0]
        assert "UEs Conectados" in ap_tr.hovertemplate
        assert "Lista de UEs" in ap_tr.hovertemplate
        assert "Sum-Capacity" in ap_tr.hovertemplate
        assert "Outage" in ap_tr.hovertemplate
        assert len(ap_tr.customdata) == len(snap.aps)

        for ap, row in zip(snap.aps, ap_tr.customdata):
            assert row[0] == ap.ap_id
            assert str(ap.num_ues) in str(row[3])
            for uid in ap.connected_ue_ids:
                assert f"UE {uid}" in str(row[4])

        total_ue_points = sum(len(tr.customdata) for tr in ue_traces)
        assert total_ue_points == len(snap.ues)
        for tr in ue_traces:
            assert "AP Conectado" in tr.hovertemplate
            assert "SINR" in tr.hovertemplate
            assert "Capacidade" in tr.hovertemplate
            assert "Status" in tr.hovertemplate

    # Valida também o grid 2x2 de KPIs instantâneos do Snapshot
    fig_kpi = build_snapshot_kpis_2x2_figure(snap)
    assert len(fig_kpi.data) == 5


def test_streamlit_static_5_tabs_and_auto_monte_carlo() -> None:
    """
    Valida o fluxo completo no Modo Estático:
      1. Apenas 5 abas visíveis (Mobilidade e Handover ocultas no modo estático).
      2. Snapshot + KPIs instantâneos carregam imediatamente sem exceções.
      3. Monte Carlo no modo 'auto' com múltiplas antenas e múltiplos algoritmos de potência
         gera automaticamente ambos os comparativos (antenna_metrics e power_metrics).
      4. Navegação de rodadas (▶) na Tabela de UEs e aplicação de preset funcionam sem erro.
    """
    at = AppTest.from_file(APP_FILE, default_timeout=60.0)
    at.run()

    assert not at.exception, f"Exceções no carregamento inicial: {[e.value for e in at.exception]}"
    assert not at.error, f"Erros no carregamento inicial: {[e.value for e in at.error]}"
    tab_labels = [t.label for t in at.tabs]
    assert "🗺️ Snapshot & Visão Geral" in tab_labels
    assert "📋 Tabela de UEs & Rodadas" in tab_labels
    assert "🚗 Mobilidade & Beam Tracking" not in tab_labels
    assert "🔄 Handover (Hard vs. Soft)" not in tab_labels

    snap = at.session_state["current_snapshot"]
    assert len(snap.aps) == 9
    assert len(snap.ues) == 4
    assert at.session_state.get("mc_result") is None

    # Dispara Monte Carlo rápido no modo 'auto' (default tem 5 antenas e 3 algoritmos)
    at.sidebar.number_input(key="sb_mc_runs").set_value(15)
    at.sidebar.text_input(key="sb_k_scenarios").set_value("1, 4")
    run_btn = next(b for b in at.sidebar.button if "Executar Monte Carlo" in b.label)
    run_btn.click().run()

    assert not at.exception, f"Exceções após Monte Carlo: {[e.value for e in at.exception]}"
    mc_res = at.session_state.get("mc_result")
    assert mc_res is not None
    assert mc_res.k_scenarios == (1, 4)
    assert len(mc_res.antenna_metrics) > 1
    assert len(mc_res.power_metrics) > 1
    assert mc_res.round_inspector is not None

    # Testa stepper ▶ na Aba 4 (Tabela de UEs & Rodadas) sem erro de session_state
    at.button(key="tab_users_next").click().run()
    assert not at.exception, f"Exceções ao avançar rodada: {[e.value for e in at.exception]}"
    assert at.session_state["tab_users_round_num"] == 2

    # Alterna visualização do Snapshot para 3D (Bônus)
    at.radio(key="tab1_view_mode").set_value("3D (Bônus)").run()
    assert not at.exception, f"Exceções no modo 3D: {[e.value for e in at.exception]}"

    # Aplica um preset dos roteiros pela sidebar e verifica sincronização
    at.sidebar.selectbox(key="sb_preset_sel").select(
        "Parte 2 Ex. 6–7 — PAPOA + Carrier Aggregation (M=16, N=2)"
    ).run()
    apply_btn = next(b for b in at.sidebar.button if "Aplicar Preset" in b.label)
    apply_btn.click().run()
    assert not at.exception, f"Exceções ao aplicar preset: {[e.value for e in at.exception]}"
    assert at.session_state["sb_M"] == 16
    assert at.session_state["sb_alloc"] == "papoa_ca"
    assert at.session_state["tab1_ant_select"] == "omni"
    assert at.session_state["tab1_pwr_select"] == "full_power"


def test_streamlit_mobile_mode_reveals_7_tabs_full_network() -> None:
    """
    Ao ativar 'Em Movimento (Mobilidade / Handover)', as 7 abas aparecem e
    simulam a rede completa (M APs × K UEs) sem exceções.
    """
    at = AppTest.from_file(APP_FILE, default_timeout=60.0)
    at.run()
    static_labels = [t.label for t in at.tabs]
    assert "🚗 Mobilidade & Beam Tracking" not in static_labels
    assert "🔄 Handover (Hard vs. Soft)" not in static_labels

    at.sidebar.radio(key="sb_ue_mode").set_value("Em Movimento (Mobilidade / Handover)").run()
    assert not at.exception, f"Exceções no modo Em Movimento: {[e.value for e in at.exception]}"
    assert not at.error, f"Erros no modo Em Movimento: {[e.value for e in at.error]}"
    mobile_labels = [t.label for t in at.tabs]
    assert "🚗 Mobilidade & Beam Tracking" in mobile_labels
    assert "🔄 Handover (Hard vs. Soft)" in mobile_labels
    assert len(mobile_labels) == len(static_labels) + 2


def test_sidebar_session_sync_and_j64_option() -> None:
    """
    Regressão (Passo 4):
      1. Desmarcar 'mrc' e 'dual_loop' na sidebar deve sincronizar tab1_ant_select /
         tab1_pwr_select para as opções ativas, sem vazar modelos desmarcados ao Monte Carlo.
      2. O seletor de feixes SMB (sb_J) deve aceitar J = 64 (compatível com SMB 32×64).
    """
    at = AppTest.from_file(APP_FILE, default_timeout=60.0)
    at.run()
    assert at.session_state["tab1_ant_select"] == "mrc"
    assert at.session_state["tab1_pwr_select"] == "dual_loop"

    j_widget = at.sidebar.selectbox(key="sb_J")
    assert "64" in j_widget.options
    at.sidebar.selectbox(key="sb_L").select(32)
    j_widget.select(64)
    at.sidebar.multiselect(key="sb_ant_models").set_value(["smb"])
    at.sidebar.multiselect(key="sb_pwr_algos").set_value(["full_power"])
    at.sidebar.number_input(key="sb_mc_runs").set_value(10)
    at.sidebar.text_input(key="sb_k_scenarios").set_value("4")
    run_btn = next(b for b in at.sidebar.button if "Executar Monte Carlo" in b.label)
    run_btn.click().run()

    assert not at.exception, f"Exceções após sincronização: {[e.value for e in at.exception]}"
    assert at.session_state["tab1_ant_select"] == "smb"
    assert at.session_state["tab1_pwr_select"] == "full_power"
    assert at.session_state["sb_J"] == 64

    mc_res = at.session_state.get("mc_result")
    assert mc_res is not None
    assert mc_res.config.antenna.L == 32
    assert mc_res.config.antenna.J == 64
    assert mc_res.config.snapshot_antenna_model == "smb"
    assert mc_res.config.snapshot_power_mode == "full_power"
    assert "mrc" not in mc_res.antenna_metrics
    assert "dual_loop" not in mc_res.power_metrics


def test_streamlit_dynamic_tab_render_run_and_frame_cap(tmp_path) -> None:
    """
    Valida a aba fixa '🎬 Simulação Dinâmica & Dataset':
      1. Sempre visível mesmo no modo estático (sem esconder atrás de 'Em Movimento').
      2. Execução curta (t_sim_s=2.0) com preset SMB 32×64 sem exceções nem erros.
      3. Animação Plotly respeita traces vetorizados (9 traces fixos) e teto <= MAX_ANIM_FRAMES.
      4. Tabela de eventos cobre as 7 colunas (incluindo beam_triggered) e aplica limite de linhas.
      5. Salvamento e recarga de .npz + .json funcionam pela própria aba.
      6. Nenhum módulo de src/simulator/ importa streamlit ou plotly.
    """
    sim_dir = Path(__file__).resolve().parents[1] / "src" / "simulator"
    for py_file in sim_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "import streamlit" not in src and "from streamlit" not in src
        assert "import plotly" not in src and "from plotly" not in src

    at = AppTest.from_file(APP_FILE, default_timeout=60.0)
    at.run()
    assert not at.exception, f"Exceções iniciais: {[e.value for e in at.exception]}"
    tab_labels = [t.label for t in at.tabs]
    assert "🎬 Simulação Dinâmica & Dataset" in tab_labels
    assert at.session_state.get("dyn_result") is None

    # Roda simulação curta (2.0 s, warm-up 0.5 s) com o preset padrão (Opção 4 — 32×64)
    at.number_input(key="dyn_t_sim_s").set_value(2.0)
    at.number_input(key="dyn_warmup_s").set_value(0.5)
    at.button(key="dyn_run_btn").click().run()
    assert not at.exception, f"Exceções após rodar dinâmica: {[e.value for e in at.exception]}"
    assert not at.error, f"Erros após rodar dinâmica: {[e.value for e in at.error]}"

    dyn_res = at.session_state.get("dyn_result")
    assert dyn_res is not None
    assert dyn_res.config.antenna_model == "smb"
    assert dyn_res.config.L == 32 and dyn_res.config.J == 64
    assert dyn_res.config.t_sim_s == 2.0
    assert "energy_efficiency_bits_j" in dyn_res.summary_kpis
    assert "beam_triggered_total" in dyn_res.summary_kpis

    # Verifica contagem fixa de 9 traces vetorizados e teto de quadros
    fig_anim, n_frames, _ = build_dynamic_animation_figure(
        dyn_res, highlight_ue=0, target_step_s=0.01, max_frames=50
    )
    assert len(fig_anim.data) == 9
    assert 1 <= n_frames <= 50
    assert n_frames <= MAX_ANIM_FRAMES

    # Tabela de eventos com as 7 colunas e teto de linhas
    df_ev, tot_ev = build_events_dataframe(
        dyn_res,
        selected_events=["outage", "ho_triggered", "ho_completed", "beam_triggered", "beam_switch"],
        max_rows=5,
    )
    assert len(df_ev) <= 5
    if tot_ev > 5:
        assert len(df_ev) == 5

    # Salvar e recarregar .npz + .json pela própria aba
    at.text_input(key="dyn_save_dir").set_value(str(tmp_path))
    at.text_input(key="dyn_save_stem").set_value("ui_smoke_run")
    at.button(key="dyn_save_btn").click().run()
    assert not at.exception, f"Exceções ao salvar .npz: {[e.value for e in at.exception]}"
    assert (tmp_path / "ui_smoke_run.npz").is_file()
    assert (tmp_path / "ui_smoke_run.json").is_file()

    at.text_input(key="dyn_load_manual").set_value(str(tmp_path / "ui_smoke_run.npz"))
    at.button(key="dyn_load_btn").click().run()
    assert not at.exception, f"Exceções ao carregar .npz: {[e.value for e in at.exception]}"
    reloaded = at.session_state.get("dyn_result")
    assert reloaded is not None and reloaded.config == dyn_res.config
