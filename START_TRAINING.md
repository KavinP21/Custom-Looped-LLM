# Your ICE upload package

Upload **`dist/recurrent850m-ice20b.zip`** through Georgia Tech ICE Open OnDemand. It includes the original base checkpoint and everything needed to set up the environment, rebuild the corpus, qualify one H100, train, resume, evaluate, and run the resulting model.

For the unattended chain, run these commands in the ICE terminal after upload.

```bash
cd /storage/ice1/6/4/kprabhakar31
unzip -n recurrent850m-ice20b.zip
cd recurrent850m-ice20b
python3 ice-chain.py
```

The launcher checks the job requests and queues setup, data preparation, audit, H100 qualification, and training in sequence. Each job submits its successor before exiting. Jobs request eight hours and data preparation and training checkpoint after about seven and a half hours. Completion is recorded in `runs/20b/complete.json`. Job logs are in `logs/`.

The launcher defaults to `ice-cpu`, `ice-gpu`, and `gpu:h100:1`. If setup cannot find Python 3.12, use `module spider python` and pass the exact module name with `--module`, or pass a shared interpreter path with `--python`. The launcher supports `--cpu-partition`, `--gpu-partition`, `--gpu-gres`, `--account`, and `--qos` if your ICE allocation needs different settings. If you uploaded the earlier ZIP, place `ice-chain.py` beside the extracted `training20b/` directory.

If a job fails, check its log, address the error, then rerun `python3 ice-chain.py` from the same directory to resume the chain. The rolling launcher was tested with a simulated Slurm scheduler. ICE must accept `sbatch` submissions from compute nodes for automatic continuation.

The step-by-step guide is **`training20b/README.md`**. Start with its upload, discovery, and setup sections. Your current ICE partition/account and Python 3.12 module must be filled in from discovery; no cluster credentials are included.

The main budget is exactly 20B additional non-padding input positions: **18B foundation + 1.8B progressive context extension + 200M instruction tuning**. A separate **20M instruction pilot** gives an earlier quality check and costs additional compute.

Local verification is recorded in `training20b/artifacts`. H100 qualification and the full training run have **not** been performed or submitted. The qualification job chooses measured settings and produces a runtime estimate; the package does not promise a particular speed or quality score.
