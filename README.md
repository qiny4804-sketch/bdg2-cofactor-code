# Cross-site day-ahead building electricity forecasting

This source package accompanies the manuscript “Model Rankings and Error Scales in Cross-Site Day-Ahead Building Electricity Forecasting”.

| Directory | Contents |
| --- | --- |
| `experiments/exp124_*`, `exp130_*`, `exp133_*` | Training and model implementations for historical baselines, Context and loss comparisons |
| `experiments/exp134_*` to `exp141_*` | Comparison audit, TiDE adaptation, sensitivity analysis, frozen holdout and building-level evaluation |
| `experiments/exp142_*` to `exp144_*` | COFACTOR transfer and annual policy replay |
| `replay_code/` | Code used to score archived predictions and verify recorded tables |
| `source_provenance.json` | Origin and release hashes for experiment and replay source files |

## Replay archived predictions

Use Python 3.13 and an extracted copy of the `BDG2_COFACTOR_REPRODUCTION_20261125.zip` input archive, available separately from the authors. This code package contains source and configuration files. The replay archive supplies frozen predictions, original evidence and the COFACTOR data snapshot.

```sh
python -m pip install -r replay_code/requirements.txt
python -B reproduce.py --inputs /path/to/extracted_archive --output /path/to/new_results
```

The command verifies input hashes and stages the inputs in a temporary directory, using the replay code in this package. It recomputes BDG2 EXP141 paired metrics and COFACTOR EXP142–144 scores and policy decisions on CPU. The output includes `verification.json`.

The experiment folders preserve the historical implementations. Their training and inference entry points also require the corresponding original data, manifests, dependencies and trained checkpoints. Site-specific paths in archived configurations are represented as project-relative paths or `LOCAL_INPUTS/` placeholders. The CPU replay command is the portable entry point for this package.

## Data and attribution

- [Building Data Genome Project 2](https://doi.org/10.1038/s41597-020-00712-x) and its [fixed source revision](https://github.com/buds-lab/building-data-genome-project-2/tree/9b97ccbe90096aff42ed4fd6493bf7ae692d7118)
- [COFACTOR Drammen dataset v3](https://doi.org/10.5281/zenodo.14752397)
- [TiDE paper](https://openreview.net/forum?id=pCbC3aQB5W) and [official implementation](https://github.com/google-research/google-research/tree/master/tide)
- [FreDF paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1457fb1e5d72cdc4ecd88bc10f916095-Abstract-Conference.html)
