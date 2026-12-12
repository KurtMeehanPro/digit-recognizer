"""Evaluate digit classifiers on held-out data."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
import torch


def build_epoch_metrics(epoch, train_loss_sum, val_loss_sum, train_correct,
                        val_correct, train_count, val_count):
    """Calculate average loss and accuracy for a completed training/validation epoch."""
    return {
        "epoch": epoch,
        "train_loss": train_loss_sum / train_count,
        "val_loss": val_loss_sum / val_count,
        "train_accuracy": train_correct / train_count,
        "val_accuracy": val_correct / val_count,
    }


def plot_validation_confusion_matrix(model, val_loader):
    """Return the validation confusion matrix and its figure for digits 0 through 9."""
    device = next(model.parameters()).device
    model.eval()
    actual_labels = []
    predicted_labels = []
    with torch.no_grad():
        for batch_images, batch_labels in val_loader:
            logits = model(batch_images.to(device))
            predicted_labels.extend(logits.argmax(dim=1).cpu().tolist())
            actual_labels.extend(batch_labels.cpu().tolist())

    matrix = confusion_matrix(actual_labels, predicted_labels, labels=list(range(10)))
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(matrix, display_labels=list(range(10))).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False,
    )
    ax.set_title("Validation confusion matrix — best model")
    fig.tight_layout()
    return matrix, fig


def build_per_class_metrics(matrix):
    """Return a table showing how well the model predicts each class.

    Confusion matrix:
        rows: actual classes
        columns: predictions

    Example layout for digits 0 through 9:

                   Predicted
               0 1 2 3 4 5 6 7 8 9
    Actual  0  . . . . . . . . . .
            1  . . . . . . . . . .
            2  . . . . . . . . . .
            3  . . . . . . . . . .
            4  . . . . . . . . . .
            5  . . . . . . . . . .
            6  . . . . . . . . . .
            7  . . . . . . . . . .
            8  . . . . . . . . . .
            9  . . . . . . . . . .

    Each dot represents a count. The diagonal contains correct predictions.
    For example, matrix[3, 5] counts actual 3s that were predicted as 5s.

    Accuracy treats each example as either "this class" or "another class."

    Scores range from 0 to 1. Any score that would require dividing by zero
    is returned as 0.
    """
    matrix = np.asarray(matrix)
    count = matrix.sum(axis=1)
    correct = matrix.diagonal()
    predicted_count = matrix.sum(axis=0)
    total = matrix.sum()
    false_positive = predicted_count - correct
    false_negative = count - correct
    true_negative = total - correct - false_positive - false_negative

    def divide(numerator, denominator):
        return np.divide(
            numerator, denominator,
            out=np.zeros_like(numerator, dtype=float), where=denominator != 0,
        )

    return pd.DataFrame({
        "Class": np.arange(len(matrix)),
        "Count": count,
        "Correctly Predicted": correct,
        "Incorrectly Predicted": false_negative,
        "Precision": divide(correct, predicted_count),
        "Recall": divide(correct, count),
        "F1": divide(2 * correct, predicted_count + count),
        "Accuracy": divide(correct + true_negative, total),
    }).set_index("Class")


# image classification function
def plot_misclassified_digit(model, val_loader, digit=3, columns=8, max_images=None,
                             validation_logits=None):
    """Choose a digit and find its validation images that were predicted incorrectly.

    Count all mistakes for that digit, then show up to the requested limit
    in an image grid. Label each image with the digit the model predicted.

    model:
        The trained model used to predict digits when validation_logits is None.
        Can be None when validation_logits is supplied.

    val_loader:
        Loads validation images and their correct digit labels in batches.
        When using saved scores, use the same images in the same order.

    digit:
        The actual digit whose mistakes to display. Defaults to 3.

    columns:
        The number of images in each row. Defaults to 8.

    max_images:
        The most images to display. None shows all mistakes for the chosen digit.
        The printed error count always includes every mistake for that digit.

    validation_logits:
        Optional saved model scores: one row per validation image, with ten
        scores for digits 0 through 9. Uses these scores instead of running
        the model again. Defaults to None.
    """
    if max_images is not None and (not isinstance(max_images, int) or max_images < 1):
        raise ValueError("max_images must be a positive integer or None")
    if validation_logits is None:
        device = next(model.parameters()).device
        model.eval()
    elif tuple(validation_logits.shape) != (len(val_loader.dataset), 10):
        raise ValueError("validation_logits must have shape (validation images, 10)")
    offset = 0
    images = []
    predictions = []
    total_errors = 0
    with torch.no_grad():
        for batch_images, batch_labels in val_loader:
            if validation_logits is None:
                predicted = model(batch_images.to(device)).argmax(dim=1).cpu()
            else:
                predicted = validation_logits[offset:offset + len(batch_labels)].argmax(1).cpu()
            offset += len(batch_labels)
            labels = batch_labels.cpu()
            mask = (labels == digit) & (predicted != labels)
            total_errors += int(mask.sum())
            remaining = int(mask.sum()) if max_images is None else max(0, max_images - len(images))
            images.extend(batch_images.cpu()[mask][:remaining])
            predictions.extend(predicted[mask][:remaining].tolist())

    print(f"Actual digit {digit}: {total_errors} misclassified validation images")
    if max_images is not None:
        print(f"Showing {len(images)} of {total_errors} errors (limit {max_images})")
    if not images:
        return None
    rows = (len(images) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.6, rows * 1.9), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, prediction in zip(axes.flat, images, predictions):
        ax.imshow(image.squeeze(0).numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Predicted {prediction}")
    title = f"Misclassified validation images — actual digit {digit}"
    if max_images is not None:
        title += f": showing {len(images)} of {total_errors} errors"
    fig.suptitle(title)
    if max_images is None:
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        fig.tight_layout(h_pad=2.0, rect=(0, 0, 1, 0.90))
    return fig


def build_error_tables(logits, labels, source_indices):
    """Turn saved prediction scores into tables of results and mistakes.

    Convert the scores to probabilities without running the model again.

    logits:
        A CPU PyTorch tensor of raw scores, shaped (number of images, 10).
        Each row contains the scores for digits 0 through 9 for one image.

    labels:
        A CPU integer PyTorch tensor containing each image's actual digit,
        in the same order as logits.

    source_indices:
        The original train.csv data-row positions for these images, in the
        same order as logits. Positions start at zero and exclude the header.

    Returns:
        A tuple of six results, in this order:
        matrix: A 10-by-10 NumPy confusion matrix. Rows are actual digits;
            columns are predicted digits.
        per_digit: A pandas table of counts, precision, recall, and F1 by digit.
        predictions: A pandas table covering every image, including its actual
            and predicted digits, probabilities, row numbers, and correctness.
        errors: The incorrectly predicted rows from predictions.
        pairs: A pandas table counting each actual/predicted mistake pair,
            sorted from most to least common.
        confidence_summary: A pandas table grouping predictions by probability
            range, with counts, mistakes, accuracy, and mean probability.

        In the tables, validation_index is the row position in logits,
        source_row_index is the original data-row position, and csv_line_number
        is source_row_index plus two.
    """
    probabilities = logits.softmax(1)
    confidence, predicted = probabilities.max(1)
    correct = predicted.eq(labels)
    matrix = confusion_matrix(labels.numpy(), predicted.numpy(), labels=list(range(10)))
    per_digit = build_per_class_metrics(matrix).rename(columns={"Count":"Support", "Incorrectly Predicted":"Errors"})
    per_digit = per_digit[["Support", "Correctly Predicted", "Errors", "Precision", "Recall", "F1"]]
    top_two = probabilities.topk(2,dim=1).values
    predictions = pd.DataFrame({"validation_index":np.arange(len(labels)), "source_row_index":source_indices,
        "csv_line_number":np.asarray(source_indices)+2, "true_digit":labels.numpy(), "predicted_digit":predicted.numpy(),
        "confidence":confidence.numpy(), "true_class_probability":probabilities[torch.arange(len(labels)),labels].numpy(),
        "top_two_margin":(top_two[:,0]-top_two[:,1]).numpy(), "correct":correct.numpy()})
    errors = predictions.loc[~predictions.correct].copy()
    pairs = pd.DataFrame([{"true_digit":i,"predicted_digit":j,"errors":int(matrix[i,j])}
                          for i in range(10) for j in range(10) if i!=j and matrix[i,j]],
                         columns=["true_digit","predicted_digit","errors"])
    pairs = pairs.sort_values(["errors","true_digit","predicted_digit"],ascending=[False,True,True])
    bins=[]
    identifiers=np.searchsorted([.5,.7,.9,.99],predictions.confidence.to_numpy(),side="right")
    for index,label in enumerate(["<50%","50–<70%","70–<90%","90–<99%","99–100%"]):
        subset=predictions.loc[identifiers==index]
        bins.append({"predicted_confidence":label,"count":len(subset),"errors":int((~subset.correct).sum()),
                     "accuracy":float(subset.correct.mean()) if len(subset) else None,
                     "mean_confidence":float(subset.confidence.mean()) if len(subset) else None})
    return matrix,per_digit,predictions,errors,pairs,pd.DataFrame(bins)


def plot_error_gallery(images, examples, title, columns=4):
    """Show selected mistakes in an image grid and return the figure.

    Label each image with its actual digit, predicted digit, model probability,
    and source row. An empty examples table displays "No misclassified examples".

    images:
        All validation images as a CPU PyTorch tensor with shape
        (number of images, 1, 28, 28) and pixel values from 0 to 1.
        The image order must match the validation_index values in examples.

    examples:
        A pandas table containing the mistakes to show, in display order.
        Each row needs validation_index, true_digit, predicted_digit,
        confidence, and source_row_index. validation_index selects an image
        from images and must not be repeated. confidence is the model probability
        for its prediction, not a guarantee that the prediction is correct.

    title:
        The text displayed above the whole grid.

    columns:
        The number of images in each row. Defaults to 4.

    Returns:
        A Matplotlib Figure. It contains the image grid, or the message
        "No misclassified examples" if examples is empty.
        The caller can display or save the figure.
    """
    if examples.validation_index.duplicated().any():
        raise ValueError("Duplicate examples in gallery")
    rows=max(1,(len(examples)+columns-1)//columns)
    fig,axes=plt.subplots(rows,columns,figsize=(columns*1.85,rows*2.5+.7),squeeze=False)
    for ax in axes.flat:ax.axis("off")
    if examples.empty:
        axes[0,0].text(0,.5,"No misclassified examples",fontsize=11)
    for ax,(_,row) in zip(axes.flat,examples.iterrows()):
        ax.imshow(images[int(row.validation_index),0].numpy(),cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        ax.set_title(f"True {int(row.true_digit)} → {int(row.predicted_digit)}\np={row.confidence:.1%}\nrow {int(row.source_row_index)}",fontsize=9)
    fig.suptitle(title,fontsize=11)
    fig.subplots_adjust(left=.02,right=.98,bottom=.04,top=.80,hspace=.8,wspace=.12)
    return fig
