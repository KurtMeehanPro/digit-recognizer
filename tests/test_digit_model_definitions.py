"""CPU-only forward and compatibility checks; no model training."""
import io
import unittest
from unittest.mock import patch
import torch
from torch import nn
from scripts.model import digit_model_definitions as definitions
from scripts.model.digit_model_train import build_model


class Bespoke28Tests(unittest.TestCase):
    def test_shape_schedule_for_both_activations_without_resize(self):
        for activation in ('relu','tanh'):
            with self.subTest(activation=activation):
                model=build_model('bespoke',activation=activation)
                observed=[];handles=[]
                for stage in model.stages:
                    for layer in (stage[0],stage[2],stage[4]):
                        handles.append(layer.register_forward_hook(lambda module,inputs,output:observed.append(tuple(output.shape[1:]))))
                with torch.no_grad():output=model(torch.zeros(2,1,28,28))
                for handle in handles:handle.remove()
                expected=[]
                for channels,size,pool in ((16,28,14),(32,14,7),(64,7,4),(128,4,2),(256,2,1)):
                    expected.extend([(channels,size,size),(channels,size,size),(channels,pool,pool)])
                self.assertEqual(observed,expected)
                self.assertEqual(tuple(output.shape),(2,10))
                self.assertTrue(torch.isfinite(output).all())
                self.assertFalse(any(isinstance(layer,nn.Upsample) for layer in model.modules()))

    def test_state_dict_roundtrip_and_factory_compatibility(self):
        model=definitions.BespokeCNN(activation='tanh');buffer=io.BytesIO();torch.save(model.state_dict(),buffer);buffer.seek(0)
        clone=build_model('bespoke',activation='tanh');clone.load_state_dict(torch.load(buffer,weights_only=True))
        images=torch.zeros(1,1,28,28)
        with torch.no_grad():self.assertTrue(torch.equal(model(images),clone(images)))
        self.assertIsInstance(build_model(),definitions.LeNet)
        self.assertIsInstance(build_model('bespoke_upsampling'),definitions.BespokeCNN_upsampling)

    def test_final_names_select_distinct_architectures_without_old_alias(self):
        conventional=build_model('bespoke')
        upsampling=build_model('bespoke_upsampling')
        self.assertIs(type(conventional),definitions.BespokeCNN)
        self.assertIs(type(upsampling),definitions.BespokeCNN_upsampling)
        self.assertEqual(len(conventional.stages),5)
        self.assertEqual(len(upsampling.stages),8)
        self.assertFalse(hasattr(definitions,'BespokeCNN28'))
        with self.assertRaises(ValueError):build_model('bespoke28')

    def test_invalid_activation_and_input_are_rejected(self):
        with self.assertRaises(ValueError):definitions.BespokeCNN(activation='invalid')
        with self.assertRaises(ValueError):definitions.BespokeCNN()(torch.zeros(1,1,224,224))


class BuildModelTests(unittest.TestCase):
    def test_only_selected_constructor_is_called_with_options(self):
        constructors = {
            "lenet": "LeNet",
            "bespoke_upsampling": "BespokeCNN_upsampling",
            "bespoke": "BespokeCNN",
        }
        for model_name, constructor_name in constructors.items():
            with self.subTest(model_name=model_name), patch.multiple(
                "scripts.model.digit_model_train",
                **{name: unittest.mock.DEFAULT for name in constructors.values()},
            ) as mocks:
                options = {} if model_name == "lenet" else {"activation": "tanh"}
                model = build_model(model_name, **options)
                self.assertIs(model, mocks[constructor_name].return_value)
                mocks[constructor_name].assert_called_once_with(**options)
                for name, constructor in mocks.items():
                    if name != constructor_name:
                        constructor.assert_not_called()

    def test_option_and_name_errors_keep_their_messages(self):
        with self.assertRaisesRegex(ValueError, "^LeNet does not accept model options$"):
            build_model("lenet", activation="tanh")
        with self.assertRaisesRegex(
            ValueError, "^model_name must be 'lenet', 'bespoke_upsampling', or 'bespoke'$"
        ):
            build_model("unknown")


if __name__=='__main__':unittest.main()
