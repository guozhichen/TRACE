"""CPU checks for the standalone model and inference interfaces."""

import unittest

import torch

from trace_eeg.bcic2a import model as bcic2a
from trace_eeg.bcic2b import model as bcic2b
from trace_eeg.openbmi import model as openbmi
from trace_eeg.optimized import (
    ROUTES,
    materialize_constraints,
    prepare_optimized,
    reference_components,
)


CASES = (
    ("bcic2a", bcic2a, 28_741),
    ("bcic2b", bcic2b, 18_985),
    ("openbmi", openbmi, 22_385),
)


def make_model(dataset, module):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        if dataset == "bcic2a":
            model = module.TRACE()
        else:
            mean = torch.zeros(module.LOGCOV_FEATURES)
            std = torch.ones_like(mean)
            if dataset == "bcic2b":
                trunk_type, outer_type = module.TRACE2bTrunk, module.TRACE2b
            else:
                trunk_type, outer_type = module.TRACEOpenBMITrunk, module.TRACEOpenBMI
            trunk = trunk_type(mean, std, mean, std)
            model = outer_type(trunk, torch.zeros(1, 512), torch.arange(512))
    return model.cpu().eval().requires_grad_(False)


def parameter_registration(model):
    return tuple((name, id(parameter)) for name, parameter in model.named_parameters())


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_parameter_counts_and_strict_state_round_trip(self):
        for dataset, module, expected_parameters in CASES:
            with self.subTest(dataset=dataset):
                source = make_model(dataset, module)
                target = make_model(dataset, module)
                self.assertEqual(
                    sum(parameter.numel() for parameter in source.parameters()),
                    expected_parameters,
                )
                with torch.no_grad():
                    for parameter in target.parameters():
                        parameter.zero_()
                state = source.state_dict()
                result = target.load_state_dict(state, strict=True)
                self.assertEqual(result.missing_keys, [])
                self.assertEqual(result.unexpected_keys, [])
                self.assertEqual(tuple(target.state_dict()), tuple(state))
                for key, value in target.state_dict().items():
                    torch.testing.assert_close(value, state[key], rtol=0, atol=0)

    def test_strict_state_load_rejects_key_mismatches(self):
        for dataset, module, _ in CASES:
            with self.subTest(dataset=dataset):
                model = make_model(dataset, module)
                missing = dict(model.state_dict())
                missing.pop(next(iter(missing)))
                with self.assertRaisesRegex(RuntimeError, "Missing key"):
                    model.load_state_dict(missing, strict=True)
                unexpected = dict(model.state_dict())
                unexpected["unexpected_parameter"] = torch.zeros(1)
                with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
                    model.load_state_dict(unexpected, strict=True)

    def test_reference_and_optimized_shapes_and_registration(self):
        for dataset, module, expected_parameters in CASES:
            with self.subTest(dataset=dataset):
                reference = make_model(dataset, module)
                optimized = make_model(dataset, module)
                optimized.load_state_dict(reference.state_dict(), strict=True)
                materialize_constraints(reference)
                materialize_constraints(optimized)
                reference_keys = tuple(reference.state_dict())
                state_keys = tuple(optimized.state_dict())
                registration = parameter_registration(optimized)
                prepared = prepare_optimized(optimized, dataset, "cpu")
                self.assertEqual(tuple(optimized.state_dict()), state_keys)
                self.assertEqual(parameter_registration(optimized), registration)
                self.assertEqual(
                    sum(parameter.numel() for parameter in optimized.parameters()),
                    expected_parameters,
                )
                generator = torch.Generator(device="cpu").manual_seed(11)
                x = torch.randn(1, 1, module.CHANNELS, module.SAMPLES, generator=generator)
                outputs = (
                    reference_components(reference, x, dataset),
                    prepared(x),
                )
                for output in outputs:
                    self.assertEqual(tuple(output), ROUTES + ("final_logits",))
                    for score in output.values():
                        self.assertEqual(tuple(score.shape), (1, module.NUM_CLASSES))
                        self.assertEqual(score.device.type, "cpu")
                        self.assertTrue(torch.isfinite(score).all().item())
                self.assertEqual(tuple(reference.state_dict()), reference_keys)
                self.assertEqual(tuple(optimized.state_dict()), state_keys)
                self.assertEqual(parameter_registration(optimized), registration)


if __name__ == "__main__":
    unittest.main()
