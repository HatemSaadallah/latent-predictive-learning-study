# Notebooks

The readable front-end of the four experiment notebooks. Each notebook states the question,
the learning rule and the pre-registered criteria, then loads the recorded metrics, shows the
figures and prints the verdicts and seed aggregates. Failed criteria are stated as plainly as
passed ones.

| Notebook | Experiment | Paper panels | Reads |
|---|---|---|---|
| [`1_single_neuron.ipynb`](1_single_neuron.ipynb) | toy single neuron, criteria T1–T5 | Fig. 2b–c, ED Fig. 8a–b | `research/experiments/r0011-toy-runs-lpl-hebbian-only/runs/r4`, `toy/figures` |
| [`2_conv_net.ipynb`](2_conv_net.ipynb) | layer-local VGG-11 on CIFAR-10, criteria C1–C7 | Fig. 3, ED Fig. 9a–d | `research/experiments/convnet/runs`, `convnet/figures` |
| [`3_swap_experiment.ipynb`](3_swap_experiment.ipynb) | swap exposure, criteria W1–W5 | Fig. 4b–c | `research/experiments/swap/runs`, `controls`, `figures` |
| [`4_spiking_network.ipynb`](4_spiking_network.ipynb) | spiking network and STDP, criteria K1–K7 and S1–S3 | Fig. 5c–h, Fig. 6, ED Fig. 7 | `research/experiments/spiking/runs`, `spiking/figures`, `stdp/runs/stdp-fig6-813941/figures` |

- The notebooks are stored executed, so they can be read on GitHub without running anything.
- They hold no logic of their own: every cell calls the package (`neuroscience_project.lpl`),
  and every number shown is computed from the recorded files when the notebook runs.
- No network is trained. Notebook 1 also runs a small live simulation of the Fig. 2c panel
  (3 seeds, 4 000 steps, under a minute on a CPU); it is labelled as a demonstration and no
  result is taken from it.
- Runs themselves are still started by each experiment's `run.sh` from its frozen
  `config.yaml`; nothing important lives only in a notebook.

## Opening them

    uv run jupyter lab notebooks/

or open the `.ipynb` files in VS Code and pick the project's environment as the kernel. Each
notebook finds the project root by itself (the folder with `pyproject.toml`), so it does not
matter where Jupyter is started.

To re-execute all four and store the outputs:

    uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
