# ProteinFoldAI (English overview)

ProteinFoldAI is an educational/research prototype for MSA-based protein structure prediction. It predicts pairwise C-alpha distance distributions, reconstructs approximate 3D C-alpha coordinates, and exports PDB files for PyMOL inspection. It is **not an AlphaFold replacement** and does not generate a complete all-atom model.

See [README.md](README.md) for full setup instructions, measured benchmark results, dataset layout, model checkpoint requirements, training/evaluation commands, limitations, and PyMOL troubleshooting.

## Features

- Transformer-based MSA encoder and pairwise distance prediction.
- Training, validation, and held-out test workflow.
- NPZ, A3M, and aligned FASTA custom input.
- C-alpha geometry checks and separate coordinate-refinement output.
- Tkinter desktop launcher and PyMOL integration.

This package includes five trained checkpoints in `checkpoints/` (including `best_msa_model_final.pt`, which is used by default for MSA prediction). The original training dataset, virtual environments, generated predictions, and evaluation artifacts are excluded. Custom prediction can run with an input MSA file and the bundled checkpoint; full training and the held-out benchmark require preparing the dataset files described in the Korean README.


## Bundled checkpoints

- `best_msa_model_final.pt` — preferred final MSA model
- `last_msa_model_final.pt` — last saved model from the final training run
- `best_msa_model.pt` — earlier MSA checkpoint
- `last_msa_model.pt` — earlier last-epoch MSA checkpoint
- `best_model.pt` — earlier non-MSA checkpoint

All five `.pt` files are tracked by the repository `.gitignore` configuration and included in this source distribution. The training dataset itself is not bundled.
