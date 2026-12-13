# ReCogDrive Research & Ablation Logs

> Structured dual-track iteration ledger modeled on `py123d_garage`'s disciplined ablation practice.
> Every architectural, loss, data, or sampling change must be logged here with its exact Git commit,
> recipe, seed count (`mean ± std`), and **both open-loop (NAVSIM / WOD-E2E / PhysicalAI) and closed-loop
> (AlpaSim / Odyssey / NavSafe-∞ / HUGSIM / NeuroNCAP)** results—including failed experiments so the team
> never repeats a disproved idea.

## Recording Discipline

1. **One variable per row**: Isolate each change against its immediate parent baseline.
2. **Multi-seed reporting**: Report `mean ± std` over >= 2–3 seeds via `python -m drivevla eval --checkpoint <seed0> <seed1> <seed2> ...`.
3. **Dual-track metrics**: Never ship a change based on open-loop ADE/PDMS alone if it regresses closed-loop collisions or off-road rate.
4. **Reproducible provenance**: Every run saves an atomic `config.yaml` next to its checkpoints; record the exact recipe name and commit SHA.

---

## Baseline Reference Table (Phase-1 Framework Parity)

| Date | Commit | Recipe / Variant | Dataset(s) | Seeds | NAVSIM 1.1 PDMS | NAVSIM 2.0 EPDMS | Closed-Loop (AlpaSim / Odyssey / NavSafe) | Status / Decision |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 2026-12 | _pending_ | `exp1_il` (InternVL3-2B, DDIM, cached/online) | NAVSIM | 1 | _baseline_ | — | — | Reference baseline (zero drift) |
| 2026-12 | _pending_ | `exp2_il` (InternVL3-2B, Flow, velocity MSE) | NAVSIM | 3 | _pending_ | _pending_ | _pending_ | Phase-2 Flow v2 control baseline |
| 2026-12 | _pending_ | `exp5_il` (Qwen3-VL, Multi-View, Flow, 5 s) | PhysicalAI-AV / WOD-E2E | 3 | — | _pending_ | _pending_ | Multi-dataset closed-loop baseline |

---

## Candidate Ablation Queue (Pending Model Phase-2 Approval)

| ID | Candidate Change | Parent | Hypothesis | Expected Risk / Watch-out | Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **M1** | Flow Head v2 (`num_noise_draws=4`, `clean_l1` w/ wrap-yaw, `uniform t`, zero-noise FP32 Euler, optional `per_step_zscore`) | `exp2_il` / `exp5_il` | Cuts planner gradient variance 4× at <3% VLM overhead; eliminates BF16 ODE drift & frame-to-frame noise flicker | `per_step_zscore` requires training from IL scratch (keep `"minmax"` for legacy ckpt fine-tuning) | _Pending user review_ |
| **M2a** | 1.0 s past front camera frame (`past_front_offset_s=1.0`, compact token budget) | Best M1 | Gives VLM direct visual cue for relative object velocity & braking without token explosion | Watch VLM step latency & memory (+150–256 tokens) | _Pending user review_ |
| **M2b** | Drop ego history trajectory (`use_ego_history=false`, keep current velocity/accel) | Best M2a | Eliminates closed-loop ego-history shortcutting & lateral drift | Open-loop L2 may look slightly noisier while closed-loop improves | _Pending user review_ |
| **M3** | Auxiliary spatial Path branch + asymmetric self-attention mask + high-dropout sparse route target points | Best M2 | Preserves AlpaSim multi-lane/fork route geometry without off-road target-point shortcutting | Must keep high route dropout (0.75–0.95) & keep actions strictly non-driven | _Pending user review_ |

---

## Explicitly Rejected Ideas (Imported Lessons — Do Not Repeat)

- **Speed noise / speed dropout / removing ego speed**: Proven destructive in closed-loop (`py123d_garage` NuRec `-28`, stalls at green lights, braking failures).
- **Unicycle actions as driven high-speed output**: Lateral drift above 8 m/s (`py123d_garage` NuRec `-5.8` to `-7.5`). Keep waypoints as the driven trajectory output.
- **Hard-frame reweighting / dropping constant-speed frames / tele-crop**: Empirically degraded closed-loop lane-keeping and overspeed control.
- **Replacing VLM backbone with CNN-BEV + CenterNet/BEV-Seg heads**: Breaks ReCogDrive's cognitive VQA & open-world reasoning core; higher BEV perception mAP did not transfer to closed-loop gains.
