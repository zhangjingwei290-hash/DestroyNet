# Protocol: Work 1 Full 45-Instance × 20-Seed × Multi-M (M=2,3,4,5) Comparative Experiment (Cai et al. 2026 Table 3 Short Budget)

## Scope
- **Benchmark**: Full 45 Real-World MOVRPTW instances (`50/150/250 × d0..2 × tw0..4`) from frozen `v5_step5_r2_frozen_20261102`.
- **Objective Dimensions**:
  - `M=2`: `(1, 2)` (Total Distance, Makespan), Das–Dennis `n_partitions=99` (`100` dirs)
  - `M=3`: `(0, 1, 2)` (Vehicles, Distance, Makespan), `n_partitions=12` (`91` dirs)
  - `M=4`: `(0, 1, 2, 3)` (+ Total Waiting), `n_partitions=7` (`120` dirs)
  - `M=5`: `(0, 1, 2, 3, 4)` (+ Total Delay), `n_partitions=5` (`126` dirs)
- **Seeds**: 20 independent search seeds `20261104..20261123`.
- **Wall-Clock Budget**: Exact Cai et al. (2026) Table 3 short budget (`19–201s` per instance, total `3,732s` per 45-instance sweep).
- **Methods (6)**:
  1. `ours`: Locked Work 1 `ObjectiveSetController` (`sa5_work1_soft_expert_multi_m_20261114/checkpoints/cycle_8.pt`, SHA256 `5cb073c55f00ed03c2260cc8b8898511720e647c0fcd4e92f83d780e6a2bd1cc`) + 16 frozen experts. No retraining.
  2. `dr_alns`: Locked faithful ICAPS 2024 `DR-ALNS-adapted` (`sa5_work1_full_baselines_multi_m_20261115/checkpoints_dr_alns/cycle_12.pt`, SHA256 `a110bb1db960c8c051bb0054707ebdd6db6a41677664a500a2b97804d3c8fd3c`). No retraining.
  3. `alns`: `MOEA/D-DRA + ALNS` (7-step SA, default roulette wheel).
  4. `alns_t`: `MOEA/D-DRA + ALNS-T` (tuned `SelectedAdaptive`: `decay=0.8`, `max_ratio=0.6`, roulette `[5.0, 3.0, 0.0, 0.0]`, 7-step SA).
  5. `nsga2`: Standard `NSGA-II` (fast non-dominated sorting + crowding distance + `RouteExchange` crossover + feasibility fallback + 1-step classical route mutation).
  6. `moead_ma`: `MOEA/D-MA` (`MOEA/D-DRA` + `RouteExchange` crossover + bounded 4-neighborhood classical memetic local search `relocate/swap/2opt/2opt_star`).

## Fairness & Concurrency Contract
- All 6 methods share the exact same common initial population (`InitialRoutes`), reference directions, objective space, physical constraint audit, and wall-clock budget.
- **Two-stage concurrency schedule (explicitly authorized by user on 2026-11-26 to finish within < 7 days without degrading `Ours` throughput)**:
  - **Stage 1 (`ours`, 2-lane symmetric)**: 4 physical cores (8 threads) per lane (`[0,1]` parent + `[2..7]` workers; `[8,9]` parent + `[10..15]` workers, `8` worker processes per lane), matching the original single-lane hardware allocation (`1` parent core + `3` worker cores). Completes all `3,600` `ours` runs (`M=2,3,4,5 × 45 IIDs × 20 seeds`) in `~1.73 days`.
  - **Stage 2 (5 baselines: `dr_alns, alns, alns_t, nsga2, moead_ma`, 4-lane symmetric)**: 2 physical cores (4 threads) per lane (`[0..3]`, `[4..7]`, `[8..11]`, `[12..15]`, `4` worker processes per lane). Completes all `18,000` baseline runs in `~4.32 days`, refreshing `analysis/by_m/M*/REPORT.md` and `analysis/CROSS_M_SUMMARY.md` after every completed `(seed, M)` wave.
  - **Limitation recorded transparently**: Stage 1 (`ours`) uses 4 physical cores/lane while Stage 2 (baselines) uses 2 physical cores/lane; per-run core allocation (`parent_affinity`, `worker_cpus`, `worker_procs`) is logged in every result JSON.
- Statistics: Both merged multi-seed archive HV/IGD+ and per-seed mean ± sample SD; exact two-sided Wilcoxon signed-rank test paired by IID (`n=45`) with Holm-2 and Holm-10 corrections.
