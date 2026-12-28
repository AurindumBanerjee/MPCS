# Running the Oxford experiments on the CSE HPC (DPU system)

**Sources.** "How to Access DPU-HPC System" (CSE, PDF) and the Computer Center page https://cc.iitj.ac.in/hpc/ (a different
login host, partly dated). Neither is a full access policy.

| Rule or fact | Source |
|:---|:---|
| Account must be activated first; log in with `ssh <user>@<cluster-host>` | CSE PDF |
| Shared system: all computation goes through the Slurm queue, none on the login node | both |
| Partitions limit run time, number of jobs and GPUs; list them with `sinfo` | CSE PDF |
| PyTorch is in the module `python/3.10.pytorch` | CSE PDF |
| Ask only for the resources you need; state memory and time in the script | Computer Center page |

**Not stated in either; ask the administrators:** partition names and limits, storage quota and backups, whether nodes have internet,
whether pip/virtual environments are allowed, rules on third-party data, acknowledgement in papers.

## Steps

1. Laptop, Git Bash, project root: `bash Oxford/hpc/make_bundle.sh` (about 240 MB; excludes WildChat, which holds real users' chats).
2. `scp mpcs_hpc.tar.gz HPC:` then `ssh HPC`
3. On the cluster:
   ```
   mkdir -m 700 mpcs && tar -xzf mpcs_hpc.tar.gz -C mpcs && cd mpcs
   sinfo                                   # choose a partition
   bash Oxford/hpc/setup_env.sh            # once
   sbatch --partition=<name> Oxford/hpc/run.sbatch                              # smoke test
   sbatch --partition=<name> Oxford/hpc/run.sbatch Oxford/learn_parameters.py   # CPU
   sbatch --partition=<name> --gres=gpu:1 Oxford/hpc/run.sbatch Oxford/datasets/longmemeval/embed_subset.py
   squeue -u $USER
   ```
   The smoke test should print 1,535 LoCoMo tasks and fixed hybrid recall@10 0.6465.

## When it is worth it

- **Yes:** embedding (about 50 minutes per run on the laptop CPU), a larger encoder, or a language model as the slow path. Only these use a GPU.
- **No:** the learner, routing and reports are small CPU jobs; run them locally.
- **Do not mix timings.** All reported latencies come from one laptop CPU. Rerun every system on the cluster if any latency is measured there.
- Cached embeddings are skipped, so embedding scripts do nothing until their `processed/*.npz` files are moved aside.
- Data licences still apply: LoCoMo and the NRC lexicon are non-commercial, so keep the folder private (`-m 700`).

**Status:** the bundle was unpacked and smoke-tested on the laptop. The setup and Slurm scripts have only been syntax-checked, not run on the cluster.
