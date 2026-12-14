"""Saved-validation alignment and honest galleries, no model execution."""
import hashlib,json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from scripts.dataset.digit_dataset_config import PIXEL_COLUMNS
from scripts.model import digit_model_metrics as m
from scripts.project.analysis import investigate_saved_errors as reports

NOTEBOOK_05_ERROR_GALLERY_MARKER = "# test-id: digit-recognizer-notebook-05-saved-error-gallery"
NOTEBOOK_05 = "notebooks/05_bespoke_conventional_cnn_performance.ipynb"


class ErrorInvestigationTests(unittest.TestCase):
    def gallery_source(self, notebook):
        sources = [
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        ]
        matches = [
            source for source in sources
            if NOTEBOOK_05_ERROR_GALLERY_MARKER in source.splitlines()
        ]
        self.assertEqual(len(matches), 1, "Expected exactly one marked Notebook 05 gallery cell")
        return matches[0]

    def read_notebook_05(self, root):
        return json.loads((root / NOTEBOOK_05).read_text(encoding="utf-8"))

    def test_investigate_saved_errors_accepts_validation_output_keyword_and_positional(self):
        from unittest.mock import patch
        expected_path=Path("saved-run/output.pt").resolve()
        for keyword_call in (False,True):
            with self.subTest(keyword_call=keyword_call):
                with patch("scripts.model.digit_model_runs.validation_path",side_effect=RuntimeError("stop before loading")) as resolve_output:
                    with self.assertRaisesRegex(RuntimeError,"stop before loading"):
                        if keyword_call:
                            reports.investigate_saved_errors(validation_output=expected_path,display_report=False)
                        else:
                            reports.investigate_saved_errors(expected_path,display_report=False)
                    resolve_output.assert_called_once_with(expected_path)

    def test_report_default_uses_input_folder_for_any_filename(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        frame,artifact,_,_=self.fixture()
        cases=[("output.pt",False,False),("output.pt",True,False),
               ("validation.pt",False,False),("validation.pt",True,False),
               ("other_scores.pt",False,False),("other_scores.pt",False,True)]
        for filename,folder_input,explicit_output in cases:
            with self.subTest(filename=filename,folder_input=folder_input,explicit_output=explicit_output), TemporaryDirectory() as temporary:
                root=Path(temporary).resolve()
                input_folder=root/"saved-run";input_folder.mkdir()
                output=input_folder/filename;output.write_bytes(b"saved prediction scores")
                checkpoint=input_folder/"checkpoint.pt";checkpoint.touch()
                artifact["checkpoint_path"]=str(checkpoint)
                # No sweep_directory is needed, even for a nonstandard filename.
                report_folder=root/"report" if explicit_output else input_folder
                report_folder.mkdir(exist_ok=True)
                summary={"validation_artifact_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),"max_per_digit":8}
                summary_path=report_folder/"summary.json"
                summary_path.write_text(json.dumps(summary))
                original_summary=summary_path.read_bytes()
                with patch("scripts.model.digit_model_runs.load_run",return_value=artifact), patch.object(reports.pd,"read_csv",return_value=frame):
                    actual=reports.investigate_saved_errors(
                        validation_output=input_folder if folder_input else output,
                        output_directory=report_folder if explicit_output else None,
                        display_report=False)
                self.assertEqual(actual,report_folder)
                self.assertEqual(summary_path.read_bytes(),original_summary)
                self.assertFalse((root/"error_investigations").exists())

    def test_per_class_metrics_supports_non_digit_classes_and_zero_support(self):
        matrix=np.array([[2,1,0],[0,1,0],[0,0,0]])
        result=m.build_per_class_metrics(matrix)
        self.assertEqual(result.index.name,"Class")
        self.assertEqual(result.index.tolist(),[0,1,2])
        self.assertEqual(result["Count"].tolist(),[3,1,0])
        self.assertAlmostEqual(result.loc[0,"Precision"],1.0)
        self.assertAlmostEqual(result.loc[0,"Recall"],2/3)
        self.assertAlmostEqual(result.loc[0,"F1"],.8)
        self.assertAlmostEqual(result.loc[0,"Accuracy"],.75)
        self.assertEqual(result.loc[2,["Precision","Recall","F1"]].tolist(),[0,0,0])

    def fixture(self):
        rng=np.random.default_rng(8);frame=pd.DataFrame(rng.integers(0,256,(100,784)),columns=PIXEL_COLUMNS);frame['label']=np.tile(np.arange(10),10)
        _,indices=train_test_split(np.arange(len(frame)),test_size=.2,random_state=42,stratify=frame.label.to_numpy())
        images=torch.tensor(frame.iloc[indices][PIXEL_COLUMNS].to_numpy(),dtype=torch.float32).reshape(-1,1,28,28)/255
        labels=torch.tensor(frame.iloc[indices].label.to_numpy())
        artifact={'dataset_sha256':hashlib.sha256(frame[['label',*PIXEL_COLUMNS]].to_numpy().tobytes()).hexdigest(),'validation_fraction':.2,'seed':42,'labels':labels,'validation_sha256':hashlib.sha256(images.numpy().tobytes()+labels.numpy().tobytes()).hexdigest(),'logits':torch.zeros(len(labels),10)}
        return frame,artifact,indices,images
    def test_exact_source_indices_and_upright_alignment(self):
        frame,a,expected,original=self.fixture();images,labels,indices=reports.aligned_saved_validation(a,frame)
        self.assertTrue(np.array_equal(indices,expected));self.assertTrue(torch.equal(images,original))
        self.assertTrue(torch.equal(labels,a['labels']));self.assertEqual(len(set(indices)),len(indices))
        a['labels']=a['labels'].roll(1)
        with self.assertRaises(ValueError):reports.aligned_saved_validation(a,frame)
    def test_nonfinite_predictions_are_rejected(self):
        frame, artifact, _, _ = self.fixture()
        artifact["logits"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "^Invalid saved validation logits$"):
            reports.aligned_saved_validation(artifact, frame)

    def test_changed_dataset_is_rejected(self):
        frame, artifact, _, _ = self.fixture()
        frame.loc[0, "pixel0"] += 1
        with self.assertRaisesRegex(ValueError, "^Raw dataset fingerprint differs from saved run$"):
            reports.aligned_saved_validation(artifact, frame)

    def test_zero_support_no_miss_and_confident_wrong_counts(self):
        logits=torch.tensor([[9.,0,0,0,0,0,0,0,0,0],[0.,9,0,0,0,0,0,0,0,0]])
        labels=torch.tensor([0,2]);matrix,metrics,predictions,errors,pairs,bins=m.build_error_tables(logits,labels,np.array([7,12]))
        self.assertEqual(int(matrix.sum()),2);self.assertEqual(metrics.loc[9,'Support'],0)
        self.assertEqual(metrics.loc[9,'F1'],0);self.assertEqual(metrics.loc[0,'Errors'],0)
        self.assertEqual(errors.validation_index.tolist(),[1]);self.assertEqual(errors.csv_line_number.tolist(),[14])
        self.assertEqual(pairs.iloc[0].to_dict(),{'true_digit':2,'predicted_digit':1,'errors':1})
        self.assertEqual(int(bins['count'].sum()),2);self.assertEqual(int(bins.errors.sum()),1)
        fig=m.plot_error_gallery(torch.zeros(2,1,28,28),errors.iloc[:0],'No misses')
        self.assertEqual(sum(len(ax.images) for ax in fig.axes),0)
        import matplotlib.pyplot as plt
        plt.close(fig)
        with self.assertRaises(ValueError):m.plot_error_gallery(torch.zeros(2,1,28,28),pd.concat([errors,errors]),'Duplicates')
    def test_marked_gallery_cell_compiles(self):
        root = Path(__file__).resolve().parents[1]
        source = self.gallery_source(self.read_notebook_05(root))
        self.assertIn('max_per_digit=8', source)
        compile(source,'<saved-errors>','exec')

    def test_notebook_imports_report_utility_without_training(self):
        from unittest.mock import patch
        root=Path(__file__).resolve().parents[1]
        notebook = self.read_notebook_05(root)
        # Verify the lookup still works if more cells are added after the gallery.
        notebook["cells"].append({"cell_type": "code", "source": ["pass"]})
        source = self.gallery_source(notebook)
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temporary:
            project = Path(temporary)
            expected = project / "best.pt"
            other = project / "different.pt"
            expected.touch()
            other.touch()
            selected = [
                {"validation_outputs": str(other), "val_loss": 0.18, "val_accuracy": 0.99},
                {"validation_outputs": str(expected), "val_loss": 0.14, "val_accuracy": 0.98},
            ]
            with patch.object(reports, "investigate_saved_errors", return_value=project) as investigate:
                namespace = {"project_root": project, "SELECTED_RUNS": selected}
                exec(compile(source, "<saved-errors>", "exec"), namespace)
            investigate.assert_called_once_with(expected, max_per_digit=8)
            self.assertEqual(namespace["ERROR_REPORT_DIRECTORY"], project)
        self.assertFalse(hasattr(m,'investigate_saved_errors'))
        self.assertFalse(hasattr(m,'aligned_saved_validation'))

    def test_utility_generates_and_reuses_complete_report(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        frame,artifact,_,_=self.fixture()
        with TemporaryDirectory() as temporary:
            folder=Path(temporary).resolve()
            output=folder/'output.pt';output.write_bytes(b'saved scores')
            checkpoint=folder/'checkpoint.pt';checkpoint.write_bytes(b'saved weights')
            artifact.update(run_id='fixture',checkpoint_path=str(checkpoint),
                            best_epoch=1,model_config={'activation':'relu'},
                            history=[{'val_loss':.1}])
            with patch('scripts.model.digit_model_runs.load_run',return_value=artifact), patch.object(reports.pd,'read_csv',return_value=frame):
                result=reports.investigate_saved_errors(output,max_per_digit=1,display_report=False)
                self.assertEqual(result,folder)
                self.assertEqual(len(list(folder.glob('*.csv'))),6)
                self.assertEqual(len(list(folder.glob('*.png'))),12)
                summary=json.loads((folder/'summary.json').read_text())
                self.assertEqual(summary['validation_count'],20)
                self.assertFalse(summary['training_or_inference_executed'])
                original=(folder/'confusion_matrix.png').read_bytes()
                reports.investigate_saved_errors(output,max_per_digit=1,display_report=False)
                self.assertEqual((folder/'confusion_matrix.png').read_bytes(),original)
                with self.assertRaisesRegex(ValueError,'different predictions/settings'):
                    reports.investigate_saved_errors(output,max_per_digit=2,display_report=False)
