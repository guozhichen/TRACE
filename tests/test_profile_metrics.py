"""CPU-only profiling and metric regressions; no checkpoints or training.

Supports unittest discovery and pytest. Expected MACs are derived from tiny
operator dimensions, including scoped exclusions and retained projections.
"""

import json
import math
import unittest

from trace_reproduce.metrics import aggregate_replicas, classification_metrics, metrics_from_confusion

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.nn.functional import linear as imported_linear
    from trace_reproduce.profile import count_graphs, count_profile, exclude_ops
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch unavailable")
class ProfileTests(unittest.TestCase):
    def test_executed_branches_grouped_convolution_and_unused_parameters(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(4, 6, 3, groups=2, bias=False)
                self.unused = nn.Linear(100, 100)

            def forward(self, values):
                return self.conv(values)

        model = Net()
        model.unused.requires_grad_(False)
        result = count_profile(model, lambda: model(torch.ones(1, 4, 9)))
        self.assertEqual(result["active_macs"], 6 * 7 * (2 * 3))
        self.assertEqual(result["parameters_total"], 36 + 10100)
        self.assertEqual(result["parameters_trainable"], 36)
        json.dumps(result, allow_nan=False)

    def test_depthwise_conv2d_and_grouped_conv3d(self):
        cases = [
            (nn.Conv2d(3, 6, (3, 2), stride=(2, 1), groups=3, bias=False),
             torch.ones(1, 3, 7, 9), "conv2d", 864),
            (nn.Conv3d(2, 4, (2, 3, 2), groups=2, bias=False),
             torch.ones(1, 2, 4, 5, 6), "conv3d", 2160),
        ]
        # Conv2d: 6*3*8 outputs x 6 terms. Conv3d: 4*3*3*5 x 12.
        for model, values, operation, expected in cases:
            with self.subTest(operation=operation):
                result = count_profile(model, lambda: model(values))
                self.assertEqual(result["active_macs"], expected)
                self.assertEqual(result["active_macs_by_operation"], {operation: expected})

    def test_linear_leading_dimensions_and_bias(self):
        model = nn.Linear(3, 4, bias=True).requires_grad_(False)
        values = torch.ones(2, 5, 3)
        result = count_profile(model, lambda: model(values))
        # [2, 5, 4] outputs x 3 terms; bias adds do not count as MACs.
        self.assertEqual(result["active_macs"], 120)
        self.assertEqual(result["active_macs_by_operation"], {"linear": 120})
        self.assertEqual(result["parameters_total"], 16)
        self.assertEqual(result["parameters_trainable"], 0)

    def test_aliases_methods_and_no_double_count(self):
        x, w = torch.ones(2, 3), torch.ones(4, 3)

        def forward():
            imported_linear(x, w)
            torch.matmul(x, w.t())
            x.matmul(w.t())
            x @ w.t()
            torch.mm(x, w.t())
            x.mm(w.t())
            torch.bmm(x[None], w.t()[None])
            x[None].bmm(w.t()[None])
            torch.einsum("bi,oi->bo", x, w)

        result = count_profile(nn.Identity(), forward)
        self.assertEqual(result["active_macs"], 9 * 2 * 3 * 4)
        self.assertEqual(len(result["records"]), 9)

    def test_bmm_keyword_arguments(self):
        left, right = torch.ones(2, 3, 4), torch.ones(2, 4, 5)
        result = count_profile(nn.Identity(), lambda: torch.bmm(input=left, mat2=right))
        self.assertEqual(result["active_macs"], 120)  # 2*3*5 outputs x 4 terms.
        self.assertEqual(result["active_macs_by_operation"], {"bmm": 120})
        self.assertEqual(len(result["records"]), 1)

    def test_broadcast_vector_and_scalar_matmul(self):
        def forward():
            torch.matmul(torch.ones(3), torch.ones(3))  # 3
            torch.matmul(torch.ones(3), torch.ones(2, 3, 5))  # 30
            torch.matmul(torch.ones(2, 4, 3), torch.ones(3))  # 24
            torch.matmul(torch.ones(2, 1, 4, 3), torch.ones(1, 5, 3, 6))  # 720

        self.assertEqual(count_profile(nn.Identity(), forward)["active_macs"], 3 + 30 + 24 + 720)

    def test_exact_function_boundaries_keep_consumer_projection(self):
        matrix, weight = torch.ones(1, 3, 3), torch.ones(2, 9)

        def parseval_roles():
            return matrix @ matrix

        def projected_series():
            recurrence = matrix @ matrix
            return F.linear(recurrence.flatten(1), weight)

        def projected():
            return F.linear(torch.bmm(matrix, matrix).flatten(1), weight)

        def outside_outputs():
            # A convolution used for boundary correction remains active.
            F.conv1d(torch.ones(1, 1, 5), torch.ones(1, 1, 3))
            return torch.einsum("bij,bjk->bik", matrix, matrix)

        def gain():
            return torch.einsum("bij,bjk->bik", matrix, matrix)

        def forward():
            parseval_roles()
            projected_series()
            projected()
            outside_outputs()
            gain()

        result = count_profile(nn.Identity(), forward)
        self.assertEqual(result["active_macs"], 18 + 18 + 9)
        self.assertEqual(result["excluded_macs_by_scope"], {
            "excluded_covariance_formation": 27,
            "excluded_matrix_function": 54,
            "excluded_spectral_transform": 54,
        })

    def test_scoped_exclusion_selects_operations_and_resets(self):
        matrix = torch.ones(3, 3)

        def forward():
            with exclude_ops("matrix_function", operations=("matmul", "bmm")):
                matrix @ matrix
                torch.bmm(matrix[None], matrix[None])
                F.linear(matrix, matrix)
            matrix @ matrix

        result = count_profile(nn.Identity(), forward, function_exclusions=False)
        self.assertEqual(result["active_macs"], 54)
        self.assertEqual(result["excluded_macs_by_scope"]["excluded_matrix_function"], 54)
        excluded = [row for row in result["records"] if row["scope"] != "active"]
        self.assertEqual(len(excluded), 2)
        self.assertTrue(all(row["scope_origin"] == "context" for row in excluded))
        self.assertEqual(count_profile(nn.Identity(), lambda: matrix @ matrix)["active_macs"], 27)

    def test_nested_exclusion_contexts_use_innermost_matching_scope(self):
        matrix, weight = torch.ones(3, 3), torch.ones(2, 3)

        def forward():
            with exclude_ops("covariance_formation"):
                matrix @ matrix
                with exclude_ops("spectral_transform", operations=("einsum",)):
                    torch.einsum("ij,jk->ik", matrix, matrix)
                    F.linear(matrix, weight)  # Still excluded by the outer scope.
            F.linear(matrix, weight)

        result = count_profile(nn.Identity(), forward, function_exclusions=False)
        self.assertEqual(result["active_macs"], 18)
        self.assertEqual(result["excluded_macs_by_scope"], {
            "excluded_covariance_formation": 45,
            "excluded_spectral_transform": 27,
        })

    def test_exclusion_context_resets_after_exception(self):
        matrix = torch.ones(3, 3)

        def forward():
            try:
                with exclude_ops("matrix_function", operations=("matmul",)):
                    matrix @ matrix
                    raise RuntimeError("leave exclusion")
            except RuntimeError:
                pass
            matrix @ matrix

        result = count_profile(nn.Identity(), forward, function_exclusions=False)
        self.assertEqual(result["active_macs"], 27)
        self.assertEqual(result["excluded_macs_by_scope"], {"excluded_matrix_function": 27})
        fresh = count_profile(nn.Identity(), lambda: matrix @ matrix, function_exclusions=False)
        self.assertEqual(fresh["active_macs"], 27)
        self.assertEqual(fresh["excluded_macs_by_scope"], {})

    def test_live_reference_descriptor_helpers_exclude_only_contractions(self):
        matrix = torch.ones(3, 3)

        def logcov_descriptors():
            return matrix @ matrix

        def joint_descriptors_single_evd():
            covariance = matrix @ matrix
            # Keep projections even if a math helper grows one in the future.
            F.linear(matrix, matrix)
            return covariance

        def _log_descriptor():
            return matrix @ matrix

        def forward():
            logcov_descriptors()
            joint_descriptors_single_evd()
            _log_descriptor()

        result = count_profile(nn.Identity(), forward)
        self.assertEqual(result["active_macs"], 27)
        self.assertEqual(result["excluded_macs_by_scope"], {
            "excluded_preprocessing": 27, "excluded_covariance_formation": 27,
            "excluded_matrix_function": 27})

    def test_eval_inference_restore_on_failure_and_success(self):
        model = nn.Sequential(nn.Linear(3, 3), nn.Dropout())
        model[1].eval()
        modes = [part.training for part in model.modules()]
        original_linear = F.linear

        def forward():
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertTrue(all(not part.training for part in model.modules()))
            model(torch.ones(1, 3))
            raise RuntimeError("forward failure")

        with self.assertRaisesRegex(RuntimeError, "forward failure"):
            count_profile(model, forward)
        self.assertEqual([part.training for part in model.modules()], modes)
        self.assertIs(F.linear, original_linear)
        result = count_profile(model, lambda: model(torch.ones(1, 3)))
        self.assertEqual(result["active_macs"], 9)
        self.assertEqual([part.training for part in model.modules()], modes)

    def test_graphs_derive_executed_reuse(self):
        model = nn.Linear(3, 2, bias=False)
        x = torch.ones(1, 3)

        def repeated():
            return model(x) + model(x)

        def reused():
            feature = model(x)
            return feature + feature

        result = count_graphs(model, repeated, model, reused)
        self.assertEqual(result["reference"]["active_macs"], 12)
        self.assertEqual(result["optimized"]["active_macs"], 6)
        self.assertEqual(result["reduction_percent"], 50)

    def test_einsum_zero_and_unsupported_contract(self):
        x = torch.ones(2, 3)
        result = count_profile(nn.Identity(), lambda: torch.einsum("bi,bi->bi", x, x))
        self.assertEqual(result["active_macs"], 0)
        with self.assertRaisesRegex(ValueError, "explicit einsum"):
            count_profile(nn.Identity(), lambda: torch.einsum("...i,...i->...", x, x))


class MetricsTests(unittest.TestCase):
    def test_confusion_and_known_values(self):
        result = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], classes=2)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(result["accuracy_percent"], 75)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 4 / 5) / 2)
        self.assertAlmostEqual(result["kappa"], 0.5)
        self.assertEqual(result, metrics_from_confusion([[1, 1], [0, 2]]))

    def test_missing_class_and_undefined_kappa(self):
        result = classification_metrics([0, 0], [0, 0], classes=3)
        self.assertEqual(result["accuracy_percent"], 100)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        self.assertIsNone(result["kappa"])
        json.dumps(result, allow_nan=False)

    def test_replicas_average_before_equal_subject_weighting(self):
        def row(subject, replica, accuracy):
            return {"subject": subject, "replica": replica,
                    "accuracy_percent": accuracy, "macro_f1": accuracy / 100, "kappa": accuracy / 100}

        result = aggregate_replicas([row(1, 0, 0), row(1, 1, 100), row(1, 2, 100), row(2, 0, 0)])
        self.assertAlmostEqual(result["metrics"]["accuracy_percent"]["mean"], 100 / 3)
        self.assertAlmostEqual(result["metrics"]["accuracy_percent"]["sample_sd"], (200 / 3) / math.sqrt(2))
        self.assertEqual([row["replicas"] for row in result["per_subject"]], [3, 1])
        self.assertNotEqual(result["metrics"]["accuracy_percent"]["mean"], 50)

    def test_nested_metrics_and_single_subject_sd(self):
        result = aggregate_replicas([{"subject": "s1", "replica": 0,
                                     "metrics": classification_metrics([0, 1], [0, 1], 2)}])
        self.assertEqual(result["metrics"]["accuracy_percent"]["mean"], 100)
        self.assertIsNone(result["metrics"]["accuracy_percent"]["sample_sd"])
        json.dumps(result, allow_nan=False)

    def test_invalid_predictions_and_confusion_fail(self):
        for truth, pred, classes in [([], [], 2), ([0.1], [0], 2), ([-1], [0], 2),
                                     ([0], [2], 2), ([[0]], [[0]], 2), ([0, 1], [0], 2)]:
            with self.subTest(truth=truth), self.assertRaises(ValueError):
                classification_metrics(truth, pred, classes)
        for confusion in [[[0, 0], [0, 0]], [[1, -1], [0, 1]], [[1.0]], [[1, 0]]]:
            with self.subTest(confusion=confusion), self.assertRaises(ValueError):
                metrics_from_confusion(confusion)

    def test_duplicates_undefined_and_nonfinite_aggregation(self):
        row = {"subject": 1, "replica": 0, "metrics": classification_metrics([0], [0], 2)}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            aggregate_replicas([row, row])
        result = aggregate_replicas([row])
        self.assertIsNone(result["metrics"]["kappa"]["mean"])
        self.assertEqual(result["metrics"]["kappa"]["undefined_subjects"], 1)
        with self.assertRaises(ValueError):
            aggregate_replicas([])
        row["metrics"]["macro_f1"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            aggregate_replicas([row])


if __name__ == "__main__":
    unittest.main()
