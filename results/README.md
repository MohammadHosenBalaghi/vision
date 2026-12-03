# Experiment outputs

This directory documents outputs without bundling datasets, checkpoints or per-run artifacts. The existing training code uses the output path configured by `dir_history_model` in [`Config.py`](../vision_project/vision/Config.py); this documentation folder does not redirect training output.

Use [`show_results.py`](../vision_project/vision/show_results.py) to inspect how past CSV files are summarized and plotted. When sharing a reviewed result, record the experiment, data split, label mapping, metric definition and commit used. Avoid publishing scores without that context.
