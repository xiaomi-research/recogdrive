# ReCogDrive Research & Ablation Logs

> Structured dual-track iteration ledger. Every architectural, loss, data, or sampling change must be logged here
> with its exact Git commit, recipe, seed count (`mean ± std`), and **both open-loop / pseudo-closed-loop
> (NAVSIM / nuScenes / WOD-E2E / PhysicalAI) and closed-loop (AlpaSim / Odyssey / NavSafe-∞ / HUGSIM / NeuroNCAP)**
> results—including failed experiments so the team never repeats a disproved idea.

## Recording Discipline

1. **One variable per row**: Isolate each change against its immediate parent baseline.
2. **Multi-seed reporting**: Report `mean ± std` over >= 2–3 seeds via `python -m drivevla eval --checkpoint <seed0> <seed1> <seed2> ...`.
3. **Dual-track metrics**: Never ship a change based on open-loop ADE/PDMS alone if it regresses closed-loop collisions or off-road rate.
4. **Reproducible provenance**: Every run saves an atomic `config.yaml` next to its checkpoints; record the exact recipe name and commit SHA.

---

## Baseline Reference Table

| Date | Commit | Recipe / Variant | Dataset(s) | Seeds | NAVSIM 1.1 PDMS | NAVSIM 2.0 EPDMS | Closed-Loop (AlpaSim / Odyssey / NavSafe) | Status / Decision |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 2026-12 | _pending_ | `exp1_il` (InternVL3-2B, DDIM, online) | NAVSIM | 1 | _baseline_ | — | — | Reference baseline (zero drift) |
| 2026-12 | _pending_ | `exp2_il` (InternVL3-2B, Flow, velocity MSE) | NAVSIM | 3 | _pending_ | _pending_ | _pending_ | Flow control baseline |
| 2026-12 | _pending_ | `exp5_il` (Qwen3-VL, Multi-View, Flow, 5 s) | PhysicalAI-AV / WOD-E2E | 3 | — | _pending_ | _pending_ | Multi-dataset baseline |

---

## Implemented Opt-In Model Switches (Default-Off, 100% Legacy Parity)

| ID | Switch / Feature | Scope | Hypothesis & Usage | Status |
| :--- | :--- | :--- | :--- | :--- |
| **#1** | `agent.flow_noise_temperature` (default `1.0`) & `agent.flow_fp32_ode` (default `false`) | Flow inference (0-retrain A/B via `drivevla eval`) | `flow_noise_temperature=0.0` starts Euler ODE deterministically from zero noise (also fixes `deterministic=True` in Flow `get_action`); `flow_fp32_ode=true` eliminates BF16 small-step accumulation drift and reduces closed-loop replanning flicker | **Implemented** — awaiting multi-seed A/B eval on trained Flow checkpoints |
| **#2** | `agent.num_noise_draws` (default `1`) | IL training (Flow / DDIM / DDPM; legacy ckpt compatible) | Reuses a single VLM forward and single cross-attention K/V projection (`attention.py` grouped queries) across `K=4` independent `(t, noise)` draws to cut planner gradient variance at minimal compute/VRAM overhead | **Implemented** — awaiting controlled cluster ablation (`K=1` vs `K=4`) |

---

## Deferred Track-Specific Items (AlpaSim / PhysicalAI-AV Closed-Loop Only)

The following items are **intentionally NOT added to the main NAVSIM / open-loop recipes** and are reserved solely for future dedicated **AlpaSim / PhysicalAI-AV (and Odyssey) continuous-route closed-loop** work:

- **Ego-history shortcut removal (`use_ego_history=false`, keeping current speed/accel)**: Helpful only in long-horizon closed-loop rollouts where predicted ego history compounds lateral drift; counterproductive on open-loop / 4 s pseudo-closed-loop benchmarks with clean recorded history.
- **High-dropout sparse continuous route target points + auxiliary spatial Path branch**: Useful only for benchmarks supplying continuous route polylines (AlpaSim / Odyssey); NAVSIM / nuScenes / WOD-E2E / NeuroNCAP / HUGSIM provide only discrete 4-way navigation commands.

---

## Explicitly Rejected Ideas (Imported Lessons — Do Not Repeat)

- **Speed noise / speed dropout / removing ego speed**: Proven destructive in closed-loop (`py123d_garage` NuRec `-28`, stalls at green lights, braking failures).
- **Unicycle actions as driven high-speed output**: Lateral drift above 8 m/s (`py123d_garage` NuRec `-5.8` to `-7.5`). Keep waypoints as the driven trajectory output.
- **Hard-frame reweighting / dropping constant-speed frames / tele-crop / Critic head**: Empirically degraded closed-loop lane-keeping and overspeed control.
- **Replacing VLM backbone with CNN-BEV + CenterNet/BEV-Seg heads**: Breaks ReCogDrive's cognitive VQA & open-world reasoning core; higher BEV perception mAP did not transfer to closed-loop gains.
