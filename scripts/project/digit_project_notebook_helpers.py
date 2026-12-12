"""Inspect models and display saved digit results from notebooks."""
import importlib

import matplotlib.pyplot as plt
import torch
from IPython.display import Markdown, display

from scripts.dataset import digit_dataset_augmentation as augmentation
from scripts.model import digit_model_definitions as definitions
from scripts.model import digit_model_training_options as training_options
from scripts.model import digit_model_metrics as metrics
from scripts.model import digit_model_train as models


def refresh_helpers():
    """Reload the helper modules so the notebook uses your latest saved changes.

    Refreshes augmentation, model definitions, metrics, training options, and
    training helpers without rerunning an experiment.

    Returns:
        None. The imported modules are refreshed in place.
    """
    importlib.reload(augmentation)
    importlib.reload(definitions)
    importlib.reload(metrics)
    importlib.reload(training_options)
    importlib.reload(models)


def check_model_expected_output(activation="relu", upsample_mode="bilinear", seed=42, model_name="bespoke"):
    """Create a bespoke model, print, and examine its input and output shapes.

    Passes one blank (all zeros) 28-by-28 grayscale image through the model on the CPU.
    This checks that the model accepts the expected input size and produces the
    expected output shape without needing an actual digit.

    Does not train the model or read a dataset.

    activation:
        Activation function to use: "relu" or "tanh". Defaults to "relu".

    upsample_mode:
        How the upsampling model enlarges images: "nearest", "bilinear", or
        "bicubic". Defaults to "bilinear". Ignored for the conventional model.

    seed:
        Random seed used before creating the model, so its initial weights
        can be reproduced. Defaults to 42.

    model_name:
        Which model to inspect: "bespoke" or "bespoke_upsampling".
        Defaults to "bespoke", the conventional model.

    Returns:
        None. Prints the model class, activation, input shape, and output shape.
    """
    models.seed_training(seed)

    # to pass in options with the model
    options = {"activation": activation}

    # add options if upsampling
    if model_name == "bespoke_upsampling":
        options["upsample_mode"] = upsample_mode

    # Build the model with the specified options we just built
    model = models.build_model(model_name, **options)

    # Create a description of the model
    model_description = f'{type(model).__name__}:'
    model_description += f' activation={activation}'
    model_description += ', input=(1, 1, 28, 28)'
    print(model_description)

    # pass in a single blank image of the expected size (1, 1, 28, 28)
    # model processes the input and returns an output tensor
    # we check the shape of the output tensor to ensure it matches expectations
    with torch.no_grad():
        output = tuple(model(torch.zeros(1, 1, 28, 28)).shape)
        print("Output shape:", output)


def show_run_details(run, loader):
    """Display project-specific examples from a verified saved run.

    - Show up to ten misclassified examples of digit 3.
    - Display the final validation image's actual digit, predicted digit,
      and scores.

    run:
        Loaded run record returned by the general model report, including
        saved validation logits and labels. No model inference is performed.

    loader:
        The matching validation loader returned with the run. Its image order
        must match the saved validation outputs.

    Returns:
        None. Displays digit examples and scores in the notebook.
    """
    display(Markdown(f"### Digit-specific examples · {run['run_id']}"))
    labels = run["labels"]

    # Show up to ten misclassified examples of digit 3.
    figure = metrics.plot_misclassified_digit(None, loader, digit=3, max_images=10,
                                              validation_logits=run["logits"])
    if figure is not None:
        display(figure)
        plt.close(figure)

    # Display the final validation image's actual digit, predicted digit, and scores.
    actual, predicted, scores = models.inspect_last_validation_prediction(run["logits"], labels)
    print(f"Actual digit: {actual} | Predicted digit: {predicted}")
    display(scores)
