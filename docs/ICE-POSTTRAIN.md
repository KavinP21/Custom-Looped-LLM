# Running the Full Post-Training Upgrade Stack on PACE ICE (H100)

Run **Stage 1 (`SFT+`) → Stage 2 (`RPO-DPO`) → Stage 3 (Batched `Dr. GRPO`)** directly on PACE ICE's free H100 right after `instruction_8k.pt` finishes (~Dec 14), without touching your running pre-training chain and without spending Colab Compute Units.

---

## Step 1 — Upload `ice-posttrain-kit.zip` to ICE (Do This Now)

From your Mac terminal:
```bash
scp /Users/kavinprabhakar/throwAway-Bench/dist/ice-posttrain-kit.zip \
  kprabhakar31@login-ice.pace.gatech.edu:/storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b/
```

Then SSH into ICE and unpack it (does **not** touch `ice-path-a-lite-fast/` or your running pre-training jobs):
```bash
cd /storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b
unzip -o ice-posttrain-kit.zip
chmod +x ice-posttrain-kit/ice_posttrain_job.sh
```

---

## Step 2 — Build the 3 Non-Benchmaxxed Datasets Now (CPU Job, ~5–10 min)

You can submit this **immediately** while pre-training is still running on GPU — it uses a CPU node only and writes `distilled_sft.jsonl`, `dpo_pairs.jsonl`, and `verifiable_prompts.jsonl` into `data/posttrain/` with 13-gram decontamination against GSM8K test, HumanEval test, MBPP test, IFEval, and MATH-500:

```bash
cd /storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b
PYTHONPATH=ice-posttrain-kit .venv-ice/bin/python ice-posttrain-kit/ice_posttrain.py submit-data --workspace .
```

Check its progress / manifest once it finishes:
```bash
squeue -u "$USER" -o "%.12i %.28j %.10T %.12M %R"
cat data/posttrain/dataset_manifest.json
```

---

## Step 3 — Submit the 3-Stage H100 Post-Training Job (Once `instruction_8k.pt` Lands)

Verify that pre-training finished and exported `runs/20b/exports/instruction_8k.pt`:
```bash
ls -lh runs/20b/exports/
```

Then submit the H100 post-training job (automatically reads your existing `training20b/pace/cluster.local.json` and runs `SFT+` → `RPO-DPO` → `Dr. GRPO` sequentially):
```bash
cd /storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b
PYTHONPATH=ice-posttrain-kit .venv-ice/bin/python ice-posttrain-kit/ice_posttrain.py submit-train --workspace .
```

- **Resumable by stage:** Each stage writes its final checkpoint (`sft_plus_final.pt`, `dpo_final.pt`, `grpo_final.pt`). If the 8-hour job ever hits walltime mid-way, just re-run the exact same `submit-train` command — completed stages are skipped automatically.
- **Monitor progress:**
  ```bash
  tail -f logs/rd20b-posttrain-*.log
  ```

---

## Step 4 — Download Your Final Checkpoints Before Dec 17

From your Mac terminal (pull both the pre-trained exports and the post-trained checkpoints):
```bash
mkdir -p /Users/kavinprabhakar/throwAway-Bench/checkpoints/final_ice
scp \
  kprabhakar31@login-ice.pace.gatech.edu:/storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b/runs/20b/exports/{anneal,context_8k,instruction_8k}.pt \
  kprabhakar31@login-ice.pace.gatech.edu:/storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b/runs/posttrain/sft_plus/sft_plus_final.pt \
  kprabhakar31@login-ice.pace.gatech.edu:/storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b/runs/posttrain/dpo/dpo_final.pt \
  kprabhakar31@login-ice.pace.gatech.edu:/storage/ice1/6/4/kprabhakar31/recurrent850m-ice20b/runs/posttrain/grpo/grpo_final.pt \
  /Users/kavinprabhakar/throwAway-Bench/checkpoints/final_ice/
```
