# Included model checkpoints

This distribution bundles all five trained checkpoint files:

| File | Role |
|---|---|
| `best_msa_model_final.pt` | Preferred final MSA checkpoint; loaded first by `predict_msa.py` |
| `last_msa_model_final.pt` | Last checkpoint saved by the final training run |
| `best_msa_model.pt` | Earlier MSA checkpoint / fallback |
| `last_msa_model.pt` | Earlier last-epoch MSA checkpoint |
| `best_model.pt` | Earlier non-MSA checkpoint |

The original training dataset is not included. Custom MSA prediction can use the bundled final MSA checkpoint and a user-provided `.npz`, `.a3m`, or aligned FASTA input. Retraining requires the dataset layout described in the project README.
