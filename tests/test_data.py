"""Run with unittest; temporary fixtures stay beside this public test module."""

from __future__ import annotations

import ast
import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from trace_data import load_target, verify_openbmi_target
from trace_data.openbmi.protocol import CHANNELS, PROTOCOL_ID, relative_bids_path
from trace_data.openbmi_cross_session.prepare_cache import prepare as prepare_cs
from trace_data.prepare import main


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        cls.root = Path(cls.temp.name)
        cls.a = cls.root / "2a"
        cls.b = cls.root / "2b"
        cls.whole = cls.root / "whole"
        cls.cs = cls.root / "cs"
        for root in (cls.a, cls.b, cls.whole, cls.cs):
            root.mkdir()
        (cls.a / "export_audit.json").write_text(json.dumps({
            "status": "PASS", "shape": [288, 22, 1001],
        }))
        for session, value in (("T", 1.0 + 2.0 ** -40), ("E", 2.0 + 2.0 ** -40)):
            x = np.full((288, 22, 1001), value, np.float64)
            x[..., -1] = 99999.0
            np.savez(cls.a / f"A01{session}.npz", x=x, y=np.arange(288) % 4)
        (cls.b / "manifest.json").write_text(json.dumps({
            "window_samples": 1000, "channels": ["EEG:C3", "EEG:Cz", "EEG:C4"],
        }))
        for session, count, value in (("04E", 4, 4.0), ("05E", 6, 5.0)):
            np.savez(cls.b / f"B01{session}.npz",
                     x=np.full((count, 1, 3, 1000), value, np.float32), y=np.arange(count) % 2)
        # No source T files exist for 2b: a target-only read must still work.
        (cls.whole / "manifest.json").write_text(json.dumps({
            "protocol": PROTOCOL_ID, "channels": list(CHANNELS),
        }))
        cls.ox = np.broadcast_to(np.arange(200, dtype=np.float32)[:, None, None, None],
                                 (200, 1, 20, 1000)).copy()
        cls.oy = np.arange(200, dtype=np.int64) % 2
        cls.sessions = np.repeat(np.array([1, 2], np.int8), 100)
        np.savez(cls.whole / "subject01.npz", x=cls.ox, y=cls.oy, session=cls.sessions)
        np.savez(cls.cs / "subject01_session2.npz", x=cls.ox[100:], y=cls.oy[100:])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_2a_loso_dtype_crop_order(self):
        x, y = load_target("bcic2a", "loso", 1, self.a)
        self.assertEqual(x.shape, (576, 22, 1000))
        self.assertEqual(x.dtype, np.float64)
        self.assertEqual(x[0, 0, 0], 1.0 + 2.0 ** -40)
        self.assertEqual(x[288, 0, 0], 2.0 + 2.0 ** -40)
        np.testing.assert_array_equal(y, np.tile(np.arange(288) % 4, 2))

    def test_2a_cross_session_preserves_1001(self):
        x, y = load_target("2a", "tte", 1, self.a)
        self.assertEqual(x.shape, (288, 22, 1001))
        self.assertEqual(x.dtype, np.float64)
        self.assertEqual(x[0, 0, 0], 2.0 + 2.0 ** -40)
        self.assertEqual(x[0, 0, -1], 99999.0)
        self.assertEqual(y.dtype, np.int64)

    def test_2b_both_protocols_only_e_in_order(self):
        for protocol in ("loso", "cross-session"):
            x, y = load_target("bcic2b", protocol, 1, self.b)
            self.assertEqual(x.shape, (10, 1, 3, 1000))
            self.assertEqual(x.dtype, np.float32)
            np.testing.assert_array_equal(x[:, 0, 0, 0], [4.] * 4 + [5.] * 6)
            np.testing.assert_array_equal(y, np.arange(10) % 2)

    def test_openbmi_loso(self):
        x, y = load_target("openbmi", "loso", 1, self.whole)
        np.testing.assert_array_equal(x, self.ox)
        np.testing.assert_array_equal(y, self.oy)
        self.assertEqual(x.dtype, np.float32)

    def test_openbmi_cross_session_split_and_whole(self):
        split = load_target("openbmi", "cs", 1, self.cs)
        whole = load_target("openbmi", "cs", 1, self.whole, openbmi_layout="subject")
        for a, b in zip(split, whole):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(split[0].shape, (100, 1, 20, 1000))

    def test_openbmi_cross_session_no_automatic_fallback(self):
        with self.assertRaises(FileNotFoundError):
            load_target("openbmi", "cross_session", 1, self.whole)

    def test_bad_subject_dataset_protocol(self):
        for subject in (0, 10, 1.0, True):
            with self.assertRaises(ValueError):
                load_target("bcic2a", "loso", subject, self.a)
        for dataset, protocol in (("missing", "loso"), ("bcic2a", "missing")):
            with self.assertRaises(ValueError):
                load_target(dataset, protocol, 1, self.a)

    def test_2a_cs_does_not_open_t(self):
        real_load = np.load
        def guarded(path, *args, **kwargs):
            self.assertNotEqual(Path(path).name, "A01T.npz")
            return real_load(path, *args, **kwargs)
        with patch("numpy.load", side_effect=guarded):
            load_target("bcic2a", "cs", 1, self.a)

    def test_whole_to_split_prepare_no_optional_dependencies(self):
        output = self.root / "from_whole"
        result = prepare_cs(None, output, [1], subject_cache_root=self.whole)
        self.assertEqual(result["expected_files"], 1)
        self.assertFalse((output / "subject01_session1.npz").exists())
        x, y = load_target("openbmi", "cs", 1, output)
        np.testing.assert_array_equal(x, self.ox[100:])
        np.testing.assert_array_equal(y, self.oy[100:])

    def test_cli_whole_prepare_direct_flags(self):
        output = self.root / "cli_whole"
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            main(["--dataset", "openbmi", "--protocol", "cross_session", "--subjects", "1",
                  "--subject-cache-root", str(self.whole), "--cache-root", str(output)])
        self.assertEqual(json.loads(printed.getvalue())["expected_files"], 1)
        self.assertTrue((output / "subject01_session2.npz").is_file())

    def test_raw_openbmi_prepare_uses_existing_parser(self):
        from trace_data.openbmi.data import build_cache
        raw = self.root / "raw_bids"
        for session in (1, 2):
            for suffix in ("eeg.bdf", "events.tsv"):
                path = raw / relative_bids_path(1, session, suffix)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
        def fake_parse(path, events):
            session = 1 if "ses-1" in str(path) else 2
            first = (session - 1) * 100
            return self.ox[first:first+100], self.oy[first:first+100], {"session": session}
        with patch("trace_data.openbmi.data.parse_session", side_effect=fake_parse) as converter:
            whole_output = self.root / "raw_whole"
            cs_output = self.root / "raw_cs"
            build_cache(raw, whole_output, [1])
            prepare_cs(raw, cs_output, [1])
            self.assertEqual(converter.call_count, 4)
        for expected, actual in zip(load_target("openbmi", "cs", 1, self.cs),
                                    load_target("openbmi", "cs", 1, cs_output)):
            np.testing.assert_array_equal(expected, actual)

    def test_optional_reference_audit_detects_signal_difference(self):
        self.assertTrue(verify_openbmi_target(1, self.whole, self.cs)["signals_equal"])
        altered = self.root / "altered"
        altered.mkdir()
        changed = self.ox[100:].copy()
        changed[0, 0, 0, 0] += 1
        np.savez(altered / "subject01_session2.npz", x=changed, y=self.oy[100:])
        with self.assertRaisesRegex(ValueError, "differs"):
            verify_openbmi_target(1, self.whole, altered)

    def test_no_heavy_imports_in_fresh_process(self):
        result = subprocess.run([sys.executable, "-B", "-c",
            "import sys,trace_data; assert not any(n in sys.modules for n in ('torch','mne','scipy','trace_eeg'))"],
            check=False, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_routes_bcic_preparation(self):
        for dataset in ("bcic2a", "bcic2b"):
            with self.subTest(dataset=dataset):
                output = self.root / ("cli_" + dataset)
                with patch("trace_data." + dataset + ".prepare_cache.build_cache",
                           return_value={"dataset": dataset}) as converter:
                    with contextlib.redirect_stdout(io.StringIO()) as printed:
                        main(["prepare", "--dataset", dataset, "--dataset-root", str(self.root),
                              "--cache-root", str(output), "--subjects", "1"])
                    converter.assert_called_once_with(self.root, output, [1])
                    self.assertEqual(json.loads(printed.getvalue())["dataset"], dataset)

    def test_cli_module_prepares_whole_cache_in_fresh_process(self):
        output = self.root / "cli_subprocess"
        result = subprocess.run([sys.executable, "-B", "-m", "trace_data",
            "--dataset", "openbmi", "--protocol", "cross_session", "--subjects", "1",
            "--subject-cache-root", str(self.whole), "--cache-root", str(output)],
            check=False, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["expected_files"], 1)
        x, y = load_target("openbmi", "cs", 1, output)
        np.testing.assert_array_equal(x, self.ox[100:])
        np.testing.assert_array_equal(y, self.oy[100:])

    def test_original_converter_formulas_unchanged(self):
        reference = os.environ.get("TRACE_DATA_REFERENCE_SRC")
        if not reference:
            self.skipTest("set TRACE_DATA_REFERENCE_SRC to the original trace_eeg directory")
        functions = {
            "bcic2a.prepare_cache": ("_find_file", "_official_labels", "_events_and_labels", "export_session"),
            "bcic2b.prepare_cache": ("official_labels", "export_one"),
            "openbmi.data": ("_normalized_channel", "_read_events", "parse_session"),
        }
        for module, names in functions.items():
            current = importlib.import_module("trace_data." + module)
            current_ast = ast.parse(Path(current.__file__).read_text(encoding="utf-8"))
            reference_ast = ast.parse((Path(reference) / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8-sig"))
            for name in names:
                original = next(node for node in reference_ast.body if isinstance(node, ast.FunctionDef) and node.name == name)
                copied = next(node for node in current_ast.body if isinstance(node, ast.FunctionDef) and node.name == name)
                copied.body = [node for node in copied.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
                original.body = [node for node in original.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
                self.assertEqual(ast.dump(copied), ast.dump(original), f"converter drift: {module}.{name}")


if __name__ == "__main__":
    unittest.main()
