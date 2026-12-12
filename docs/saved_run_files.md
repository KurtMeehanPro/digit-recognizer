# Saved Run Files and Checkpoint Selection

A training run can produce its most accurate model at one epoch and its lowest
validation loss at another. The training loop runs for the planned number of
epochs and saves a checkpoint for each criterion. Both can come from the same
epoch.

## How the checkpoints are chosen

1. **Highest validation accuracy.** Choose the epoch that misclassifies the fewest
   digits in the validation set. If two epochs tie on accuracy, prefer the one
   with lower validation loss. If both metrics tie, keep the earlier epoch.
2. **Lowest validation loss.** Look for good accuracy while paying attention to
   validation loss “turnaround”: when loss stops decreasing and starts increasing.
   Loss reflects how much probability the model assigns to the correct answers,
   so it can rise even while accuracy holds steady or improves. A rise is a signal
   to look back, not a rule to stop training. If loss drops further later, the
   lower-loss checkpoint replaces the earlier one.

## Example: Two checkpoints from the same run

The ten-epoch run behind our **99.321% Kaggle submission** saved these checkpoints:

| Selection | Epoch | Validation accuracy | Validation loss |
| --- | ---: | ---: | ---: |
| Highest validation accuracy | 9 | 99.4405% | 0.1040 |
| Lowest validation loss | 1 | 99.2024% | 0.0380 |

Stopping at the first increase in validation loss would have missed epoch 9.
We used the highest-accuracy checkpoint for that submission. See the
[Kaggle Score Comparison](evaluations/kaggle_score_comparison.md) for the other submissions.

## What the run saves

**Highest validation accuracy**

- `checkpoint_accuracy.pt`: Model weights from the epoch with the highest validation accuracy.
- `checkpoint_accuracy_output.pt`: The validation outputs and run metadata for that epoch.

**Lowest validation loss**

- `checkpoint.pt`: Model weights from the epoch with the lowest validation loss.
- `output.pt`: The validation outputs and run metadata for that epoch.

The output files contain the true labels, raw prediction scores, and model and
split settings when available. The checkpoint files contain weights for
inference, not optimizer state for resuming training.

**Other run files**

- `config.json`: Training settings.
- `history.json`: Training and validation metrics by epoch.
- `run.log`: Training log, including any errors.

If a training sweep is interrupted or fails, the run’s README marks it “Interrupted or failed.”
