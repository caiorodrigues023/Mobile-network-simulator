# Andamento Atual do Projeto

Este documento resume o estado atual da implementação do simulador dinâmico em relação aos requisitos técnicos (**R1–R9**) da **Parte 1** e às etapas futuras da **Parte 2**.

---

## 1. Requisitos já implementados (Parte 1)

### R1 — Geometria e Cenário
- **Onde está:** `src/simulator/entities.py`, `src/simulator/channel.py`, `src/simulator/config.py`.
- **Como funciona:** posiciona $M$ APs em um grid uniforme dentro de uma área quadrada $L \times L$ (em metros), suporta $K$ UEs simultâneos, calcula as distâncias AP-UE a cada passo, determina o AP servidor e os APs vizinhos, opera em recurso único de frequência e identifica eventos de *outage* quando a SINR cai abaixo do limiar configurado (`GAMMA_MIN_DB = -10.0` dB).

### R2 — Motor de Mobilidade
- **Onde está:** `src/simulator/mobility.py` (`DynamicMobilityState`, `init_mobility_state`, `step_mobility_state`).
- **Como funciona:** executa movimento retilíneo uniforme vetorizado para $K$ UEs dentro de `[lo, hi]²`. A cada intervalo de decisão (`next_turn_step`), cada UE sorteia com probabilidade `p_turn` uma mudança de direção de $\pm 45^\circ$ (`turn_angle_deg = 45.0`, modo `discrete` ou `continuous`). Ao atingir qualquer borda (incluindo quinas), o motor aplica reflexão elástica, mantendo trajetórias contínuas dentro da área simulada.

### R3 — Modelo de Canal Dinâmico
- **Onde está:** `src/simulator/channel.py` (`compute_ar1_coefficients`, `init_dynamic_channel`, `step_dynamic_channel`) e `tests/test_dynamic_physics.py`.
- **Como funciona:** modela a evolução temporal correlacionada por meio de filtros autorregressivos de primeira ordem (**AR-1**) para:
  - **Shadowing (Gudmundson):** $\rho_s = \exp(-(v \cdot \Delta t) / d_{\text{corr}})$, atualizado em Neper com inovação $\sqrt{1 - \rho_s^2}\,\sigma_x w_s[n]$.
  - **Fast fading (Jakes/Rayleigh):** $\rho_f = J_0(2\pi (v \cdot f_c / c)\Delta t)$, atualizado no domínio complexo com inovação $\sqrt{1 - \rho_f^2}\,\sigma_r (w_I[n] + j w_Q[n])$.
  - A inicialização já parte da distribuição estacionária, preservando média e variância ao longo da simulação.

### R4 — Processamento Espacial (parcial)
- **Onde está:** `src/simulator/antennas.py` (`smb_gains`, `_smb_weights`, `omni_gains`).
- **Como funciona:** disponibiliza o módulo **Switched Multi-Beam (SMB)** baseado em *Uniform Circular Array* (UCA) com $L$ antenas e $J$ feixes, além da configuração **Omni** (`omni_gains`, ganho unitário) para comparação de referência.

### R5 — Controle de Potência
- **Onde está:** `src/simulator/allocation.py` (`pc_dpc_fixed`, `DPC_Dual_Loop_Vectorized`, `pc_dual_loop`).
- **Como funciona:** fornece os algoritmos de potência fixa (`fixed`), **UD-DPC** (`dpc_fixed`) e **Dual-Loop** (`dual_loop`, com laço interno UD-DPC e laço externo de ajuste de alvo de SINR e bloqueio), selecionáveis e parametrizáveis por cenário.

### R6 — Baseline de Gerência de Mobilidade (estrutura)
- **Onde está:** `src/simulator/handover.py` e `src/simulator/config.py`.
- **Como funciona:** implementa a lógica reativa de *handover* e *beam switching* sobre o mesmo eixo temporal e canal dinâmico dos demais módulos, com suporte a histerese (`HANDOVER_HYSTERESIS_DB`) e limiares.

### R7 — Métricas e Logs
- **Onde está:** `src/simulator/metrics.py`, `src/simulator/dataset_io.py`, `src/simulator/dynamic_plots.py`.
- **Como funciona:** extrai e exporta traces temporais estruturados por UE e por instante de simulação contendo SINR, eficiência espectral (SE), eventos de *outage*, comandos/decisões tomadas e identificação do cenário/seed.

### R8 — Arquitetura de Software
- **Onde está:** `src/simulator/dynamic_sim.py`, `src/simulator/policies.py`, `src/simulator/schemas.py`.
- **Como funciona:** separa a simulação em módulos independentes (canal, mobilidade, antenas, controle de potência, handover, políticas e métricas), permitindo habilitar/desabilitar *beamforming*, *power control* e funções de RRM por configuração e acoplar futuramente agentes de inferência na Parte 2.

### R9 — Reprodutibilidade
- **Onde está:** `src/simulator/rng.py` e `src/simulator/schemas.py`.
- **Como funciona:** deriva e registra explicitamente as sementes aleatórias (*seeds*) para cada componente estocástico (inicialização, mobilidade, shadowing, fading, ruído), garantindo reprodutibilidade entre execuções e comparação justa entre cenários.

---

## 2. Requisitos e definições que ainda faltam

1. **Calibração do cenário baseline (R1 + Calibração):**
   - Definir e fixar os parâmetros padrão de área ($L$), número de APs ($M$) e número de UEs ($K$) para os estudos comparativos.
   - Calibrar a potência fixa de transmissão dos UEs para atingir **~10% de outage com SMB**.
2. **Variáveis do modelo de canal dinâmico (R3):**
   - Definir os valores padrão das variáveis do modelo de canal (como parâmetros de propagação/correlação temporal $d_{\text{corr}}$, frequência da portadora $f_c$, variância de shadowing $\sigma_x$ e demais parâmetros de canal para o cenário de referência).
3. **Erro de estimação e lag temporal no canal (R4):**
   - Definir os parâmetros padrão de variância do erro gaussiano de estimação de canal e do lag temporal ($\Delta T$) na estimação/seleção de feixes.
4. **Parâmetros realistas do baseline de mobilidade (R6):**
   - Alinhar com o orientador os passos de tempo ($\Delta t$) e os valores de histerese/limiar para *handover* e *beam switching* (atualmente `HANDOVER_HYSTERESIS_DB = 0.0` em `src/simulator/config.py`).
5. **Parte 2 — Gerência de Mobilidade Proativa via Redes Neurais:**
   - Projetar e treinar a rede neural (ex.: MLP/LSTM) por *Behavioral Cloning* usando o dataset gerado na Parte 1.
   - Implementar o modo de **Intenção de Mobilidade** (antecipação de troca de AP/feixe reduzindo *Measurement Reports*).
   - Executar campanhas comparativas (outage por lag, número de handovers, overhead de sinalização e SINR médio) contra o baseline reativo.
