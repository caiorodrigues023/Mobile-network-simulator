# ---------------------------------------------------------------------------
# dataset_io.py — Persistência .npz + .json e extração de features (R7)
# ---------------------------------------------------------------------------

from __future__ import annotations

import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .dynamic_sim import (
    ACTION_COLUMNS,
    EVENT_COLUMNS,
    KPI_COLUMNS,
    SERV_RSSI_COLUMNS,
    DynamicSimResult,
)
from .schemas import DynamicSimConfig

DATASET_SCHEMA_VERSION: str = "1.0.0"

_REQUIRED_TENSORS: tuple[str, ...] = (
    "t_s",
    "states_rssi_ap",
    "states_rssi_serv_beams",
    "states_serv_rssi",
    "states_idx",
    "kpis",
    "actions",
    "events",
)

_OPTIONAL_FINAL_ARRAYS: tuple[str, ...] = (
    "final_xy",
    "final_heading_rad",
    "final_z_shad",
    "final_h_ray",
    "final_serving_ap",
    "final_serving_beam",
)


def _resolve_run_paths(path: str | Path) -> tuple[Path, Path]:
    """Resolve o par ``(npz_path, json_path)`` a partir de ``.npz``, ``.json`` ou prefixo."""
    p = Path(path)
    if p.suffix == ".npz":
        return p, p.with_suffix(".json")
    if p.suffix == ".json":
        return p.with_suffix(".npz"), p
    return Path(f"{p}.npz"), Path(f"{p}.json")


def _get_git_commit() -> Optional[str]:
    """Retorna o hash ``HEAD`` do repositório Git, ou ``None`` se indisponível."""
    repo_hint = Path(__file__).resolve().parents[2]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_hint),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha if sha else None


def _json_safe(obj: Any) -> Any:
    """Converte recursivamente escalares/arrays NumPy em tipos JSON estritos."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _build_column_metadata(
    config: DynamicSimConfig,
    *,
    has_raw_rssi: bool,
) -> dict[str, list[str]]:
    """Retorna os nomes exatos de todas as colunas dos tensores salvos."""
    tag = "l3" if config.l3_alpha < 1.0 else "raw"
    cols: dict[str, list[str]] = {
        "states_rssi_ap": [f"ap_{m}_best_rssi_{tag}_dbm" for m in range(config.M)],
        "states_rssi_serv_beams": [
            f"serv_beam_{b}_rssi_{tag}_dbm" for b in range(config.j_eff)
        ],
        "states_serv_rssi": list(SERV_RSSI_COLUMNS),
        "states_idx": [
            "serving_ap",
            "serving_beam",
            *[f"best_beam_ap_{m}" for m in range(config.M)],
        ],
        "kpis": list(KPI_COLUMNS),
        "actions": list(ACTION_COLUMNS),
        "events": list(EVENT_COLUMNS),
    }
    if has_raw_rssi:
        cols["states_rssi_ap_raw"] = [f"ap_{m}_best_rssi_raw_dbm" for m in range(config.M)]
    return cols


def save_run_npz(
    result: DynamicSimResult,
    path: str | Path,
    *,
    compressed: bool = True,
    extra_metadata: Optional[dict[str, Any]] = None,
) -> tuple[Path, Path]:
    """
    Salva uma rodada do motor dinâmico em disco como par ``.npz`` + ``.json`` sidecar.

    O ``.json`` registra ``schema_version``, ``config`` completo, ``ap_xy``,
    representação explícita de RSSI (L3 vs. bruto / ``log_raw_rssi``), nomes de
    todas as colunas, shapes/dtypes, ``git_commit`` (quando disponível) e
    ``summary_kpis`` (incluindo EE em ``bits/J`` e contadores separados de
    sinalização).

    Retorna ``(npz_path, json_path)``.
    """
    missing = [name for name in _REQUIRED_TENSORS if getattr(result, name) is None]
    if missing:
        raise ValueError(
            "DynamicSimResult não contém tensores temporais obrigatórios "
            f"({', '.join(missing)}); execute a simulação com save_logs=True."
        )

    npz_path, json_path = _resolve_run_paths(path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {"ap_xy": np.asarray(result.ap_xy)}
    for name in _REQUIRED_TENSORS:
        arrays[name] = np.asarray(getattr(result, name))

    has_raw_rssi = result.states_rssi_ap_raw is not None
    if has_raw_rssi and result.states_rssi_ap_raw is not None:
        arrays["states_rssi_ap_raw"] = np.asarray(result.states_rssi_ap_raw)

    for name in _OPTIONAL_FINAL_ARRAYS:
        val = getattr(result, name)
        if val is not None:
            arrays[name] = np.asarray(val)

    if compressed:
        np.savez_compressed(npz_path, **arrays)
    else:
        np.savez(npz_path, **arrays)

    cfg = result.config
    rssi_repr = {
        "states_rssi_ap": "l3_filtered" if cfg.l3_alpha < 1.0 else "raw_unfiltered",
        "states_rssi_serv_beams": "l3_filtered" if cfg.l3_alpha < 1.0 else "raw_unfiltered",
        "states_serv_rssi": ["raw_instantaneous", "l3_filtered"],
        "l3_alpha": float(cfg.l3_alpha),
        "log_raw_rssi": bool(cfg.log_raw_rssi),
        "states_rssi_ap_raw_present": bool(has_raw_rssi),
        "unit": "dBm",
        "reference_pilot_dbm": float(cfg.effective_p_ref_dbm),
    }

    metadata: dict[str, Any] = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "compressed": bool(compressed),
        "npz_file": npz_path.name,
        "config": _json_safe(cfg.to_dict()),
        "ap_xy": _json_safe(result.ap_xy),
        "rssi_representation": rssi_repr,
        "columns": _build_column_metadata(cfg, has_raw_rssi=has_raw_rssi),
        "shapes": {k: list(v.shape) for k, v in arrays.items()},
        "dtypes": {k: str(v.dtype) for k, v in arrays.items()},
        "summary_kpis": _json_safe(result.summary_kpis),
    }
    if extra_metadata is not None:
        metadata["extra_metadata"] = _json_safe(extra_metadata)

    json_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return npz_path, json_path


def load_run_metadata(path: str | Path) -> dict[str, Any]:
    """Lê apenas o sidecar ``.json`` de uma rodada salva (sem carregar os tensores)."""
    _, json_path = _resolve_run_paths(path)
    if not json_path.is_file():
        raise FileNotFoundError(f"Arquivo de metadados JSON não encontrado: {json_path}")
    return json.loads(json_path.read_text(encoding="utf-8"))


def load_run_npz(path: str | Path) -> DynamicSimResult:
    """
    Carrega uma rodada salva por :func:`save_run_npz` restaurando um
    :class:`DynamicSimResult` com shapes, dtypes, ``config`` e ``summary_kpis``.
    """
    npz_path, json_path = _resolve_run_paths(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Arquivo NPZ não encontrado: {npz_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Arquivo de metadados JSON não encontrado: {json_path}")

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    config = DynamicSimConfig.from_dict(meta["config"])
    summary_kpis = dict(meta["summary_kpis"])

    with np.load(npz_path, allow_pickle=False) as data:
        keys = set(data.files)
        missing = [name for name in _REQUIRED_TENSORS if name not in keys]
        if missing:
            raise ValueError(
                f"Arquivo NPZ incompleto ({npz_path}); faltando: {', '.join(missing)}"
            )

        ap_xy = (
            np.array(data["ap_xy"], copy=True)
            if "ap_xy" in keys
            else np.asarray(meta["ap_xy"], dtype=np.float64)
        )
        loaded: dict[str, Optional[np.ndarray]] = {
            name: np.array(data[name], copy=True) for name in _REQUIRED_TENSORS
        }
        loaded["states_rssi_ap_raw"] = (
            np.array(data["states_rssi_ap_raw"], copy=True)
            if "states_rssi_ap_raw" in keys
            else None
        )
        for name in _OPTIONAL_FINAL_ARRAYS:
            loaded[name] = np.array(data[name], copy=True) if name in keys else None

    return DynamicSimResult(
        config=config,
        ap_xy=ap_xy,
        summary_kpis=summary_kpis,
        t_s=loaded["t_s"],
        states_rssi_ap=loaded["states_rssi_ap"],
        states_rssi_serv_beams=loaded["states_rssi_serv_beams"],
        states_serv_rssi=loaded["states_serv_rssi"],
        states_idx=loaded["states_idx"],
        kpis=loaded["kpis"],
        actions=loaded["actions"],
        events=loaded["events"],
        states_rssi_ap_raw=loaded["states_rssi_ap_raw"],
        final_xy=loaded["final_xy"],
        final_heading_rad=loaded["final_heading_rad"],
        final_z_shad=loaded["final_z_shad"],
        final_h_ray=loaded["final_h_ray"],
        final_serving_ap=loaded["final_serving_ap"],
        final_serving_beam=loaded["final_serving_beam"],
    )


def extract_top_n_features(
    run: DynamicSimResult | str | Path,
    top_n: int = 4,
    *,
    include_warmup: bool = False,
    use_raw_rssi: bool = False,
    fill_rssi_dbm: float = -200.0,
) -> dict[str, Any]:
    """
    Extrai tensores de entrada e rótulos prontos para pós-processamento na Parte 2
    (Behavioral Cloning MLP/LSTM), selecionando os ``top_n`` APs vizinhos mais
    fortes de cada UE em cada instante **sem** usar ``ue_id`` como feature.

    Parâmetros
    ----------
    run : DynamicSimResult | str | Path
        Resultado em memória ou caminho para ``.npz`` / ``.json``.
    top_n : int
        Número de APs vizinhos (excluindo o AP servidor) a incluir. Quando
        ``top_n > M - 1``, as posições extras são preenchidas com ``ap_idx = -1``,
        ``rssi = fill_rssi_dbm`` e ``margin = 0.0``.
    include_warmup : bool
        Se ``False`` (padrão), descarta ticks anteriores a ``warmup_s``.
    use_raw_rssi : bool
        Se ``True``, usa ``states_rssi_ap_raw`` (exige ``log_raw_rssi=True``).
    fill_rssi_dbm : float
        Valor sentinela finito (dBm) usado em padding e potência de UE bloqueado.

    Retorna
    -------
    dict[str, Any]
        Contém ``t_s``, ``features (T, K, F)``, ``feature_names``, ``top_n_ap_idx``,
        ``top_n_best_beam_idx``, ``top_n_rssi_dbm``, ``top_n_margin_db``,
        ``serv_beams_rssi (T, K, J_eff)``, ``serving_ap``, ``serving_beam``,
        ``labels_expert_ap``, ``labels_expert_beam``, ``labels_a3_ho_target_ap``,
        ``labels_a3_beam_target``, ``events``, ``rssi_source`` e ``n_valid_neighbors``.
    """
    top_n = int(top_n)
    if top_n < 1:
        raise ValueError(f"top_n deve ser >= 1, recebido {top_n}")

    res = load_run_npz(run) if isinstance(run, (str, Path)) else run
    if (
        res.t_s is None
        or res.states_rssi_ap is None
        or res.states_rssi_serv_beams is None
        or res.states_serv_rssi is None
        or res.states_idx is None
        or res.kpis is None
        or res.actions is None
        or res.events is None
    ):
        raise ValueError(
            "DynamicSimResult não contém tensores temporais; execute com save_logs=True."
        )

    if use_raw_rssi:
        if res.states_rssi_ap_raw is None:
            raise ValueError(
                "use_raw_rssi=True exige que a rodada tenha sido executada com log_raw_rssi=True."
            )
        rssi_ap_full = res.states_rssi_ap_raw
        rssi_source = "raw"
    else:
        rssi_ap_full = res.states_rssi_ap
        rssi_source = "l3" if res.config.l3_alpha < 1.0 else "raw"

    t_full = res.t_s
    if include_warmup:
        mask = np.ones(t_full.shape[0], dtype=bool)
    else:
        warmup_t = res.config.warmup_steps * res.config.dt_s
        mask = t_full >= (warmup_t - 1e-9)
        if not np.any(mask):
            raise ValueError("Nenhum tick permaneceu após descartar o período de warm-up.")

    t_sel = np.asarray(t_full[mask], dtype=np.float32)
    rssi_ap = np.asarray(rssi_ap_full[mask], dtype=np.float32)  # (T, K, M)
    serv_beams = np.asarray(res.states_rssi_serv_beams[mask], dtype=np.float32)  # (T, K, J_eff)
    serv_rssi = np.asarray(res.states_serv_rssi[mask], dtype=np.float32)  # (T, K, 2)
    idx_arr = np.asarray(res.states_idx[mask], dtype=np.int16)  # (T, K, 2 + M)
    kpis_arr = np.asarray(res.kpis[mask], dtype=np.float32)  # (T, K, 9)
    actions_arr = np.asarray(res.actions[mask], dtype=np.int16)  # (T, K, 6)
    events_arr = np.asarray(res.events[mask], dtype=np.uint8)  # (T, K, 7)

    T_sel, K, M = rssi_ap.shape
    J_eff = serv_beams.shape[2]
    serving_ap = idx_arr[:, :, 0]
    serving_beam = idx_arr[:, :, 1]
    best_beam_per_ap = idx_arr[:, :, 2:]  # (T, K, M)

    serv_inst = serv_rssi[:, :, 0]
    serv_l3 = serv_rssi[:, :, 1]
    serv_ref = serv_inst if use_raw_rssi else serv_l3

    n_avail = min(top_n, max(0, M - 1))
    top_ap_idx = np.full((T_sel, K, top_n), -1, dtype=np.int16)
    top_beam_idx = np.full((T_sel, K, top_n), -1, dtype=np.int16)
    top_rssi = np.full((T_sel, K, top_n), float(fill_rssi_dbm), dtype=np.float32)
    top_margin = np.zeros((T_sel, K, top_n), dtype=np.float32)

    if n_avail > 0:
        masked = rssi_ap.astype(np.float64, copy=True)
        grid_t = np.arange(T_sel)[:, None]
        grid_k = np.arange(K)[None, :]
        masked[grid_t, grid_k, serving_ap.astype(np.intp)] = -np.inf
        # Ordenação estável decrescente (em empates, menor índice de AP vence)
        order = np.argsort(-masked, axis=2, kind="stable")[:, :, :n_avail]
        top_ap_idx[:, :, :n_avail] = order.astype(np.int16)
        picked_rssi = np.take_along_axis(rssi_ap, order, axis=2)
        top_rssi[:, :, :n_avail] = picked_rssi
        top_margin[:, :, :n_avail] = (picked_rssi - serv_ref[:, :, None]).astype(np.float32)
        top_beam_idx[:, :, :n_avail] = np.take_along_axis(best_beam_per_ap, order, axis=2)

    p_tx_raw = kpis_arr[:, :, 7]
    p_tx_feat = np.where(np.isfinite(p_tx_raw), p_tx_raw, np.float32(fill_rssi_dbm)).astype(
        np.float32
    )
    pending_ho_feat = actions_arr[:, :, 3].astype(np.float32)

    feature_blocks: list[np.ndarray] = [
        serv_inst[:, :, None],
        serv_l3[:, :, None],
        top_rssi,
        top_margin,
        p_tx_feat[:, :, None],
        pending_ho_feat[:, :, None],
    ]
    feature_names: list[str] = [
        "rssi_inst_serv_dbm",
        "rssi_l3_serv_dbm",
        *[f"top_{i + 1}_neighbor_rssi_dbm" for i in range(top_n)],
        *[f"top_{i + 1}_neighbor_margin_db" for i in range(top_n)],
        "p_tx_dbm",
        "pending_ho_flag",
    ]

    if J_eff > 1:
        serv_best_beam_rssi = np.max(serv_beams, axis=2).astype(np.float32)
        serv_best_beam_margin = (serv_best_beam_rssi - serv_l3).astype(np.float32)
        feature_blocks.extend(
            [serv_best_beam_rssi[:, :, None], serv_best_beam_margin[:, :, None]]
        )
        feature_names.extend(["serv_best_beam_rssi_dbm", "serv_best_beam_margin_db"])

    features = np.concatenate(feature_blocks, axis=2).astype(np.float32, copy=False)

    return {
        "t_s": t_sel,
        "features": features,
        "feature_names": tuple(feature_names),
        "top_n_ap_idx": top_ap_idx,
        "top_n_best_beam_idx": top_beam_idx,
        "top_n_rssi_dbm": top_rssi,
        "top_n_margin_db": top_margin,
        "serv_beams_rssi": serv_beams,
        "serving_ap": serving_ap,
        "serving_beam": serving_beam,
        "labels_expert_ap": actions_arr[:, :, 4],
        "labels_expert_beam": actions_arr[:, :, 5],
        "labels_a3_ho_target_ap": actions_arr[:, :, 0],
        "labels_a3_beam_target": actions_arr[:, :, 1],
        "events": events_arr,
        "rssi_source": rssi_source,
        "n_valid_neighbors": int(n_avail),
    }
