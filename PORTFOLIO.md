# Mohammad Hosen Balaghi | Selected AI Projects

I work on applied machine learning for physiological time series and images. My projects cover preparing data, training PyTorch models, and evaluating them with metrics suited to the task.

## 1. Pain estimation from physiological signals

My master's research explores pain-intensity estimation using physiological recordings. I prepared data from the experimental and clinical PainMonit datasets, compared signal representations and models, and evaluated performance at the participant level.

- [Time-series model code](https://github.com/MohammadHosenBalaghi/cnn_lstm_signall-pain-): 1D CNN, LSTM, and CNN–LSTM model definitions in PyTorch.
- [PainMonit data preparation](https://github.com/MohammadHosenBalaghi/pian-files): notebooks for reading, inspecting, and processing the signal data. PainMonit was published by its original authors; the public notebooks and model definitions are components of the project, not the full thesis.

## 2. COCO image classification

A PyTorch project for predicting which object categories are present in each image. The current workflow maps COCO category IDs to multilabel targets, trains a compact CNN, records validation micro-F1, and includes a synthetic end-to-end test.

- [Project overview and setup](README.md)
- [Training entry point](scripts/train_coco.py)
- [Tests](tests/test_coco.py)

## Hardware experience

Additional work includes a documented color-display demo on an LPC1768 board and an ESP32-CAM image-streaming prototype with a Python viewer. These are separate from the public machine-learning repositories linked above.

## Research references

[PMD](https://github.com/MohammadHosenBalaghi/PMD), [XAI in Pain Research](https://github.com/MohammadHosenBalaghi/XAIinPainResearch), [MAE](https://github.com/MohammadHosenBalaghi/mae), and [RobustSleepNet](https://github.com/MohammadHosenBalaghi/RobustSleepNet) build on existing research repositories. They are listed here as references, not as independently authored projects.
