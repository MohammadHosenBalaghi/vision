# Results and reproducibility

The current entry point writes `metrics.json` and `best.pt` to the specified output directory. The report records model run arguments, device, PyTorch version, image counts, COCO category IDs, and per-epoch metrics. Checkpoints are selected by validation micro-F1 at a fixed sigmoid threshold of 0.5.

Generated outputs and datasets are not included. For a portfolio result, report the commit, dataset split, class mapping, seed, and selected epoch. A `--limit` run is a smoke test, not a score on the full dataset. Legacy scripts and notebooks use their own metrics and output locations.
