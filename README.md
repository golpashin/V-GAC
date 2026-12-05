# V-GAC

**Viscosity-Informed Generative Actor-Critic for High-Dimensional Stochastic Optimal Control**

This repository contains implementations of the Viscosity-Informed Generative Actor-Critic (V-GAC) method for the one-dimensional Eikonal equation, stochastic Euler rigid-body stabilization, and deterministic Van der Pol time-optimal control. The Eikonal example also includes transformed and untransformed PINN comparisons. The default parameter values in the code match those used in the numerical experiments reported in the paper.

## Repository layout

The paths below are relative to the repository root. Run each command from its listed folder after activating the environment.

| Folder | Description | GPU command |
| --- | --- | --- |
| `eikonal/` | Actor-free V-GAC used for the Eikonal figure | <pre>python main.py --gpus 4</pre> |
| `eikonal/seed_experiment/vgac/` | Actor-free V-GAC for the Eikonal seed experiments | <pre>python main.py --gpus 1</pre> |
| `eikonal/seed_experiment/pinn_transformed/` | PINN with the Kruzkov-transformed value function | <pre>python main.py --gpus 1</pre> |
| `eikonal/seed_experiment/pinn_untransformed/` | PINN with the untransformed value function | <pre>python main.py --gpus 1</pre> |
| `euler/` | V-GAC for stochastic Euler rigid-body stabilization | <pre>python main.py --gpus 8</pre> |
| `van_der_pol/` | Single-seed V-GAC for deterministic Van der Pol time-optimal control | <pre>python main.py --gpus 8</pre> |
| `van_der_pol/multiseed_code/` | Same Van der Pol problem, with four independent seeds | <pre>python main.py --gpus 8</pre> |

Each implementation has its own configuration and uses the same file organization:

- `main.py` — command-line entry point
- `config.py` — configuration, parameters, and training schedules
- `problem.py` — problem and domain definitions, with rollout environments where used
- `networks.py` — neural networks used by the implementation
- `method.py` — losses, sampling, and diagnostic calculations
- `runtime.py` — checkpoint, random-generator, and runtime helpers, including distributed infrastructure
- `train.py` — training loop, logging, and saving

`README.md`, `LICENSE.txt`, `.gitignore`, and `environment.yml` are shared at the repository root.

## Requirements

- Python 3.11.14
- PyTorch 2.6.0, NumPy 2.3.5, and TensorBoard 2.20.0
- Conda, Mamba, or Micromamba
- Linux and NVIDIA GPUs for Euler, Van der Pol, and distributed Eikonal training

The Eikonal implementations also support CPU training. Each Eikonal seed-experiment implementation uses one process, on either CPU or one GPU.

The multi-seed Van der Pol trainer uses a C compiler (`cc` on the system path) to accelerate CPU rollouts when available. It falls back to NumPy if compilation is unavailable or fails. Set `use_c_rollout = False` in `van_der_pol/multiseed_code/config.py` to use NumPy for every rollout.

## Create the environment

The shared environment installs Python 3.11.14, PyTorch 2.6.0 with CUDA 12.4, NumPy 2.3.5, and TensorBoard 2.20.0. These are the core package versions used to run the experiments. GPU execution requires a compatible NVIDIA driver.

From the repository root, using micromamba:

```bash
micromamba create -f environment.yml -y
micromamba activate vgac
```

The same file can be used with `conda env create -f environment.yml` or `mamba env create -f environment.yml`.

For a CPU-only Eikonal installation, an alternative is:

```bash
micromamba create -n vgac_cpu -c conda-forge python=3.11.14 numpy=2.3.5 tensorboard=2.20.0 pip -y
micromamba run -n vgac_cpu python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
micromamba activate vgac_cpu
```

## Run an example

Activate the environment, then change into the directory of the example before running `main.py`. This keeps each example's checkpoints and logs in its own folder.

For example, from the repository root:

```bash
cd euler
python main.py --gpus 8
```

All GPU training reported in this work used NVIDIA A10 GPUs, each with 24 GB of GPU memory. The GPU counts in the table follow the training notes in each `main.py`. Euler and the single-seed Van der Pol trainer used 16 CPU rollout workers each. The Eikonal figure implementation uses seed 7 and four GPUs.

To run any Eikonal implementation on CPU, enter its directory and use:

```bash
python main.py --gpus 0
```

## Configuration and seed experiments

Edit the `config.py` in the implementation's directory to change its parameters.

Each realization in `eikonal/seed_experiment/` trains one seed (seeds 0-9). Set `seed` in the relevant `config.py` and use separate checkpoint and log directories for each realization.

For a single Van der Pol run, set `seed` in `van_der_pol/config.py`. For the eight-seed experiment reported in the paper, we ran the multi-seed trainer twice on eight GPUs. We set `seeds` in `van_der_pol/multiseed_code/config.py` to `(0, 1, 2, 3)` for the first run (the default) and `(4, 5, 6, 7)` for the second. Each seed trained its own networks on two GPUs and used four CPU rollout processes to advance sixteen environment streams. Each run writes four-seed averages of its training metrics to TensorBoard. For each metric, the eight-seed mean at a step recorded in both runs is the arithmetic mean of the two four-seed means.

```bash
cd van_der_pol/multiseed_code
python main.py --gpus 8
```

For comparisons with an existing run, retain its seed, training parameters, hardware allocation, and software versions. For the multi-seed Van der Pol experiment, use the same seed tuple for each batch and match the number of GPUs and CPU rollout processes per seed, as well as the rollout integrator (C or NumPy). Changing the process layout can affect sampling, batching, and the order of floating-point operations. CPU and GPU runs need not produce identical numerical results.

## Checkpoints and TensorBoard

By default, each trainer writes checkpoints to `checkpoints/` and TensorBoard events to `runs/`, relative to the current working directory. Checkpoints include `latest.pt` and numbered iteration snapshots. Saving and logging frequencies are set in `config.py`.

To view an example's logs, run this command from its directory:

```bash
tensorboard --logdir runs
```

For the Eikonal, Euler, and single-seed Van der Pol trainers, automatic resume uses the configured checkpoint directory. To select a checkpoint explicitly, add `--resume checkpoints/latest.pt` to the training command. Use `--log-dir` to select the TensorBoard event directory. An ordinary resume uses the saved log directory unless `resume_log_dir` is set. The multi-seed Van der Pol trainer uses the ordered seed tuple in its output paths. The following paths are relative to `van_der_pol/multiseed_code/` for the default seeds.

| Output | Path |
| --- | --- |
| Checkpoints for seed 0 | `checkpoints/seeds_0_1_2_3/seed_0/` |
| TensorBoard events for seed 0 | `runs/seeds_0_1_2_3/seed_0/` |
| Mean TensorBoard scalars across the four seeds | `runs/seeds_0_1_2_3/means_0_1_2_3/` |

Each of the other seeds has its own `seed_<n>/` directories. To view just the mean, run `tensorboard --logdir runs/seeds_0_1_2_3/means_0_1_2_3` from the multi-seed folder. For this trainer, `--log-dir` sets the root for both individual and mean logs.

With `auto_resume = True`, rerunning `python main.py --gpus 8` resumes the newest checkpoint iteration available for every selected seed. Keep the same seed tuple and order to reuse the default output paths. To select a snapshot explicitly, use a filename such as `--resume ckpt_iter_020000.pt` or `--resume latest.pt`. Each seed directory must contain that filename, and the completed iteration, environment steps, PPO samples processed, and PPO update counts must agree across seeds.

To extend a completed run, increase `total_iterations` in `config.py` and launch the same command. The original schedule horizon is retained. Resume with the same training configuration, device arrangement, and process count. For multi-seed Van der Pol runs, the GPU count must match the saved count **per seed**. To start a separate run, choose fresh checkpoint and log directories.

## Citation

If you use this code in your research, please cite:

Alen E. Golpashin, Gokul Puthumanaillam, Melkior Ornik, and Bruce A. Conway. *Viscosity-Informed Generative Actor-Critic for High-Dimensional Stochastic Optimal Control*. arXiv:2605.15668, 2026.

[Paper](https://arxiv.org/abs/2605.15668) | [PDF](https://arxiv.org/pdf/2605.15668)

```bibtex
@misc{golpashin2026vgac,
  title = {{Viscosity-Informed Generative Actor-Critic for High-Dimensional Stochastic Optimal Control}},
  author = {Golpashin, Alen E. and Puthumanaillam, Gokul and Ornik, Melkior and Conway, Bruce A.},
  year = {2026},
  eprint = {2605.15668},
  archivePrefix = {arXiv},
  primaryClass = {math.OC},
  doi = {10.48550/arXiv.2605.15668},
  url = {https://arxiv.org/abs/2605.15668}
}
```

## License

This repository is distributed under the MIT License. See [LICENSE](LICENSE.txt).
