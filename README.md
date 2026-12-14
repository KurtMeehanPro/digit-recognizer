# Digit Recognizer

## Overview

An image-classification project for the
[Kaggle Digit Recognizer competition](https://www.kaggle.com/competitions/digit-recognizer/overview),
using MNIST data to identify handwritten digits from 0 through 9.

The project explores the labeled data, compares convolutional neural networks
(CNNs), and tests how training choices such as rotation augmentation affect
predictions. The notebooks walk through those experiments, from inspecting the
data to examining which digits the trained models still get wrong.

## Results Summary

**[Kaggle Score Comparison](docs/evaluations/kaggle_score_comparison.md)** compares
four submissions to see how the amount of training data and the way checkpoints
were selected affected Kaggle accuracy.

**Best submission:** The conventional bespoke CNN (run A1) scored **99.321% on Kaggle**.

### Other testing data points

- **Local validation:** The same A1 checkpoint scored **99.4405%**, with 47 errors
  across 8,400 images.
- **Earlier Kaggle baseline:** The LeNet-style CNN scored **98.10% on Kaggle**.

## Documentation

- **[Kaggle Score Comparison](docs/evaluations/kaggle_score_comparison.md)** compares four submissions to see how the amount of training data and the way checkpoints were selected affected Kaggle accuracy.
- [Digit Recognizer CNN Architectures and Training Experiments (PowerPoint)](docs/digit-recognizer-overview.pptx): Compares the LeNet-style baseline with the two bespoke CNN architectures and shows how later experiments varied rotation, learning rate, and regularization.
- [Model implementation choices](docs/model_implementation_choices.md): Architectures, notebook roles, and future options.
- [Example Prediction Changes With and Without Rotation (PDF)](docs/evaluations/example_prediction_changes_with_and_without_rotation.pdf): A side-by-side look at which predictions improved or got worse in an earlier experiment.
- [Compare Training Runs for Exact Reproducibility](docs/compare_training_runs.md): Check whether two saved runs produced identical weights and validation outputs.
- [Saved Run Files and Checkpoint Selection](docs/saved_run_files.md): What each training run saves, why it keeps two checkpoints, and how the two choices can differ.

## Layout

| Category | Location | What’s there |
| --- | --- | --- |
| **Data** | `data/` | Excluded from Git. |
| | `data/raw/` | Where the Kaggle dataset is downloaded. |
| | `data/runs/<run_id>/` | A single run’s checkpoint, validation outputs, settings, history, logs, and notes. |
| | `data/runs/experiments/<sweep_id>/` | One folder per sweep, even if it trains only one model. Its `status.json` records the sweep settings, progress, and completed run IDs. Those IDs point to the individual folders under `data/runs/`. |
| **Documentation** | `docs/` | See [Documentation](#documentation). |
| **Notebooks** | [`notebooks/`](notebooks/) | Data exploration, model development, and training experiments. See [Digit Recognizer CNN Architectures and Training Experiments (PowerPoint)](docs/digit-recognizer-overview.pptx) for the walkthrough. |
| **Scripts** | `scripts/dataset/` | Dataset configuration, loading helpers, and sanity checks. |
| | `scripts/model/` | Model architecture, training helpers, evaluation metrics, and saved-run records. |
| | `scripts/project/` | Experiment orchestration, displays, and standalone tools. |
| **Tests** | [`tests/`](tests/) | Regression tests for data handling, models, and experiment workflows. |

## Setup

This project used **Python 3.14.8**. Install the dependencies listed in
[requirements.txt](requirements.txt):

```bash
python -m pip install -r requirements.txt
```

### Run the tests

After installing the dependencies, run from the repository root:

```bash
python -m unittest discover -s tests -p 'test_digit_*.py'
```

The tests use small fixtures and temporary files. You don't need Kaggle credentials,
competition data, saved checkpoints, or a GPU. The full suite was verified on macOS.
Native Windows execution has not been verified. This is separate from running
the managed training sweep, which currently requires Apple MPS.

### Kaggle Authentication

Authenticate with Kaggle before downloading competition data. Generate an API token in your [Kaggle account settings](https://www.kaggle.com/settings/api) and save the token in `~/.kaggle/access_token`, as described in the [KaggleHub authentication instructions](https://github.com/Kaggle/kagglehub#authenticate).

Accept the [competition rules](https://www.kaggle.com/competitions/digit-recognizer/rules) on Kaggle.

## Dataset sanity check

From the project root, run:

```bash
python scripts/dataset/digit_dataset_sanity.py
```

The script downloads missing competition files to `data/raw/` and loads the data.
It checks:

- Training and test column names and order.
- Pixel values are present, finite whole numbers from 0 through 255.
- Training labels are present, finite whole numbers from 0 through 9.

Outputs:

- A success message after each passing check.
- Training and test dataset shapes.
- Counts by training label.

A failed check stops the script with an error.
