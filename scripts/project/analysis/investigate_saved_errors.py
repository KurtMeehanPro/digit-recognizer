"""Investigate saved validation predictions without rerunning the model."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
import torch

from scripts.model.digit_model_metrics import build_error_tables, plot_error_gallery


def aligned_saved_validation(artifact, frame):
    """Rebuild the validation set and confirm it matches the saved run.

    Use the saved split settings to recover the same images in the same order.
    Raise ValueError if the dataset, labels, image order, or saved scores fail
    the checks.

    artifact:
        A dictionary loaded from the saved validation-output file. Contains
        the split seed and fraction, labels, prediction scores, and fingerprints
        used to check the dataset and validation images.

    frame:
        A pandas table containing the original train.csv rows, including the
        label column and pixel columns, in their original order.

    Returns:
        A tuple of images, labels, and indices, all in saved validation order.
        images is a CPU float32 PyTorch tensor shaped (N, 1, 28, 28), with
        pixel values from 0 to 1. labels is a CPU integer PyTorch tensor.
        indices is a NumPy array of original train.csv data-row positions,
        starting at zero and excluding the header. Add two for CSV line numbers.
        A row's position in these returned arrays is its validation_index.
    """
    import hashlib
    from sklearn.model_selection import train_test_split
    from scripts.dataset.digit_dataset_config import PIXEL_COLUMNS

    IMAGE_RESHAPE = (-1, 1, 28, 28)
    digest = hashlib.sha256(frame[["label", *PIXEL_COLUMNS]].to_numpy().tobytes()).hexdigest()

    if digest != artifact["dataset_sha256"]:
        raise ValueError("Raw dataset fingerprint differs from saved run")

    _, indices = train_test_split(np.arange(len(frame)),
        test_size=artifact["validation_fraction"], random_state=artifact["seed"], stratify=frame["label"].to_numpy())

    images = torch.tensor(frame.iloc[indices][PIXEL_COLUMNS].to_numpy(), dtype=torch.float32).reshape(IMAGE_RESHAPE) / 255.0
    labels = torch.tensor(frame.iloc[indices]["label"].to_numpy(), dtype=torch.long)
    fingerprint = hashlib.sha256(images.numpy().tobytes() + labels.numpy().tobytes()).hexdigest()
    logits = artifact["logits"].detach().cpu()
    if not torch.equal(labels, artifact["labels"].cpu()) or fingerprint != artifact["validation_sha256"]:
        raise ValueError("Saved labels/order do not match reconstructed upright validation images")
    if tuple(logits.shape) != (len(labels), 10) or not torch.isfinite(logits).all():
        raise ValueError("Invalid saved validation logits")
    return images, labels, indices


def investigate_saved_errors(validation_output, output_directory=None, max_per_digit=8, display_report=True):
    """Build an error report from saved scores without training or rerunning the model.

    Check that the saved scores match the validation images, then save tables,
    a summary, a confusion matrix, and image grids. The grids show the first
    mistakes in validation order for each actual digit. A separate table lists
    every mistake, sorted by the model's probability for its prediction.

    validation_output:
        The path to a saved validation-output file, or a run folder containing
        output.pt. Its saved checkpoint must still exist. The original dataset
        is read from data/raw/train.csv.

    output_directory:
        The folder for the report files. If None, use the folder containing
        validation_output.
        If summary.json already exists, its saved-output fingerprint and image
        limit must match; the existing report files are then reused.

    max_per_digit:
        The most mistakes to show for each actual digit, from 1 through 8.
        Defaults to 8. Counts and tables still cover all mistakes.

    display_report:
        Whether to display the report's figures and tables in the notebook.
        Defaults to True. False still creates or reuses the report files.

    Returns:
        A pathlib.Path pointing to the folder containing the report files,
        whether newly created or reused.
    """
    import hashlib,json
    from pathlib import Path
    from scripts.dataset.digit_dataset_config import PROJECT_ROOT
    if not isinstance(max_per_digit,int) or not 1<=max_per_digit<=8:
        raise ValueError("max_per_digit must be an integer from 1 through 8")
    path=Path(validation_output).resolve()
    from scripts.model.digit_model_runs import load_run, validation_path
    path=validation_path(path).resolve()
    artifact=load_run(path)
    if not Path(artifact["checkpoint_path"]).is_file():
        raise FileNotFoundError("The selected run's saved checkpoint is missing.")
    frame=pd.read_csv(PROJECT_ROOT/'data/raw/train.csv')
    images,labels,source_indices=aligned_saved_validation(artifact,frame)
    matrix,per_digit,predictions,errors,pairs,bins=build_error_tables(artifact['logits'],labels,source_indices)
    if output_directory is None:
        directory = path.parent
    else:directory=Path(output_directory)
    if (directory/'summary.json').is_file():
        metadata=json.loads((directory/'summary.json').read_text())
        if metadata['validation_artifact_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest() or metadata['max_per_digit']!=max_per_digit:
            raise ValueError("Existing report belongs to different predictions/settings")
    else:
        directory.mkdir(parents=True,exist_ok=True)
        per_digit.to_csv(directory/'per_digit_metrics.csv')
        predictions.to_csv(directory/'validation_predictions.csv',index=False)
        pairs.to_csv(directory/'confusion_pairs.csv',index=False)
        errors.sort_values(['confidence','validation_index'],ascending=[False,True]).to_csv(directory/'confident_errors.csv',index=False)
        bins.to_csv(directory/'confidence_summary.csv',index=False)
        np.savetxt(directory/'confusion_matrix.csv',matrix,fmt='%d',delimiter=',')
        fig,ax=plt.subplots(figsize=(8,7.5))
        ConfusionMatrixDisplay(matrix,display_labels=list(range(10))).plot(ax=ax,cmap='Blues',values_format='d',colorbar=False)
        ax.set_title(f"Saved {artifact['model_config']['activation'].upper()} validation — {int(len(labels)-len(errors)):,}/{len(labels):,} correct")
        fig.tight_layout();fig.savefig(directory/'confusion_matrix.png',dpi=160);plt.close(fig)
        shown=[]
        for digit in range(10):
            digit_errors=errors.loc[errors.true_digit==digit]
            examples=digit_errors.head(max_per_digit)
            shown.extend(examples.validation_index.tolist())
            fig=plot_error_gallery(images,examples,f"True digit {digit}: showing {len(examples)} of {len(digit_errors)} misses")
            fig.savefig(directory/f'true_digit_{digit}_misses.png',dpi=160);plt.close(fig)
        # Overview contains the same examples as the individual digit galleries.
        fig,axes=plt.subplots(10,max_per_digit,figsize=(max_per_digit*1.65,17.5),squeeze=False)
        for digit in range(10):
            examples=errors.loc[errors.true_digit==digit].head(max_per_digit)
            total=int((errors.true_digit==digit).sum())
            for ax in axes[digit]:ax.axis('off')
            for ax,(_,row) in zip(axes[digit],examples.iterrows()):
                ax.imshow(images[int(row.validation_index),0].numpy(),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                ax.set_title(f"{digit} → {int(row.predicted_digit)} · {row.confidence:.1%}\nrow {int(row.source_row_index)}",fontsize=8)
            axes[digit,0].text(-.18,.5,f"True {digit}\n{len(examples)}/{total}",transform=axes[digit,0].transAxes,ha='right',va='center',fontsize=9)
        fig.suptitle('Saved winner: first up to eight misses per true digit\nModel probabilities are not calibrated certainty; blank slots mean fewer available errors.',fontsize=12)
        fig.tight_layout(rect=(.035,0,1,.96));fig.savefig(directory/'all_digit_misses.png',dpi=180);plt.close(fig)
        summary={"run_id":artifact['run_id'],"checkpoint_path":artifact['checkpoint_path'],"selected_epoch":artifact['best_epoch'],
            "selection":"Checkpoint selected by minimum validation loss within saved run",
            "model_config":artifact["model_config"],"selected_validation_loss":artifact["history"][artifact["best_epoch"]-1]["val_loss"],
            "validation_artifact":str(path),"validation_artifact_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "checkpoint_sha256":hashlib.sha256(Path(artifact['checkpoint_path']).read_bytes()).hexdigest(),
            "dataset_sha256":artifact['dataset_sha256'],"validation_sha256":artifact['validation_sha256'],
            "validation_count":len(labels),"errors":len(errors),"correct":len(labels)-len(errors),"accuracy":float(predictions.correct.mean()),
            "errors_by_true_digit":{str(d):int((errors.true_digit==d).sum()) for d in range(10)},
            "max_per_digit":max_per_digit,"displayed_unique_errors":len(shown),"displayed_validation_indices":shown,
            "gallery_selection":"first errors in validation order per true digit; overview repeats individual-gallery examples",
            "source_index_convention":"zero-based train.csv data row; csv_line_number=source_row_index+2; validation_index is saved prediction order",
            "confidence_note":"softmax probability, not calibrated certainty",
            "wrong_at_least_90_percent":int((errors.confidence>=.9).sum()),"wrong_at_least_99_percent":int((errors.confidence>=.99).sum()),
            "mean_error_confidence":float(errors.confidence.mean()) if len(errors) else None,
            "median_error_confidence":float(errors.confidence.median()) if len(errors) else None,
            "macro_f1":float(per_digit.F1.mean()),"training_or_inference_executed":False}
        (directory/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    if display_report:
        from IPython.display import display,Image,Markdown
        display(Markdown(f"### Error investigation — {artifact['run_id']} · selected epoch {artifact['best_epoch']}"))
        print('Saved checkpoint:',artifact['checkpoint_path'])
        print(f'Selection: saved run, minimum validation loss; accuracy {predictions.correct.mean():.2%}.')
        print('Confidence is model softmax probability, not calibrated certainty. Row IDs are zero-based source CSV data rows.')
        display(Image(filename=str(directory/'confusion_matrix.png'),width=650));display(per_digit)
        display(pairs.head(12));display(bins)
        display(errors.sort_values(['confidence','validation_index'],ascending=[False,True]).head(12))
        for digit in range(10):display(Image(filename=str(directory/f'true_digit_{digit}_misses.png'),width=740))
    return directory
