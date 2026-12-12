# Compare Training Runs for Exact Reproducibility

This comparison checks whether two saved runs produced exactly the same model
weights, validation labels, and raw prediction scores (logits).

From the project root with the Python environment active, run:

```bash
python -m scripts.project.analysis.compare_training_runs
```

With no arguments, the script compares the two most recently modified validation
outputs that have matching checkpoint files.

To compare specific runs, pass the paths to both saved validation outputs:

```bash
python -m scripts.project.analysis.compare_training_runs \
  data/runs/FIRST_RUN_ID/output.pt \
  data/runs/SECOND_RUN_ID/output.pt
```

Replace the two run IDs with your actual folder names. Each output must have
its matching checkpoint. Compare runs evaluated on the same validation images
in the same order. The script reports exact matches and, when the logit shapes
match, the largest score difference and the number of changed predictions.
