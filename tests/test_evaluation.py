from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import compute_binary_metrics, find_best_threshold
from src.evaluation.slice_analysis import SliceSpec, analyse_slices, format_slice_table
from src.utils.hashing import atomic_write_json, dataset_fingerprint, image_cache_key


class HeldOutEvaluationTests(unittest.TestCase):
    def test_serialization_preserves_threshold_precision(self):
        threshold = 0.4321987654321
        result = compute_binary_metrics([0, 1], [0.2, 0.8], threshold)
        self.assertEqual(result.to_dict()["threshold"], threshold)

    def test_default_does_not_choose_a_better_test_threshold(self):
        result = compute_binary_metrics([0, 0, 1, 1], [.1, .2, .3, .4])
        self.assertEqual(result.threshold, .5)
        self.assertEqual(result.f1, 0)
        self.assertEqual(find_best_threshold([0, 0, 1, 1], [.1, .2, .3, .4]), .3)

    def test_none_threshold_is_not_implicit_calibration(self):
        with self.assertRaises(ValueError):
            compute_binary_metrics([0, 1], [.1, .9], None)

    def test_precision_recall_threshold_alignment(self):
        threshold = find_best_threshold([0, 1, 1, 0], [.1, .3, .7, .8])
        self.assertEqual(threshold, .3)
        self.assertAlmostEqual(compute_binary_metrics([0, 1, 1, 0], [.1, .3, .7, .8], threshold).f1, .8)

    def test_invalid_and_empty_arrays_are_rejected(self):
        cases = [([], []), ([0], [.1, .2]), ([0, 2], [.2, .5]), ([0, 1], [float('nan'), .8]),
                 ([0, 1], [.1, 1.1]), ([[0, 1]], [[.1, .9]]), ([.3, 1], [.1, .9])]
        for truth, scores in cases:
            with self.subTest(truth=truth, scores=scores), self.assertRaises(ValueError):
                compute_binary_metrics(truth, scores)

    def test_single_class_auc_is_undefined_and_ap_is_not_silently_zero(self):
        result = compute_binary_metrics([1, 1], [.6, .8])
        self.assertIsNone(result.auroc)
        self.assertEqual(result.avg_precision, 1)
        self.assertIn("undefined", result.summary())
        with self.assertRaises(ValueError):
            find_best_threshold([1, 1], [.6, .8])

    def test_slices_share_threshold_and_validate_alignment(self):
        entries = [{"group": "a"}, {"group": "a"}, {"group": "b"}, {"group": "b"}]
        specs = [SliceSpec(x, lambda entry, x=x: entry['group'] == x) for x in ['a', 'b']]
        result = analyse_slices(entries, [0, 1, 0, 1], [.1, .4, .2, .7], specs, 1, threshold=.6)
        self.assertEqual([r.metrics.threshold for r in result], [.6, .6])
        self.assertEqual(result[0].metrics.f1, 0)
        with self.assertRaises(ValueError):
            analyse_slices(entries[:1], [0, 1], [.2, .3])

    def test_single_class_slice_is_reported_without_inventing_auc(self):
        result = analyse_slices([{}, {}], [1, 1], [.7, .8], [SliceSpec('all', lambda e: True)], 1)
        self.assertIn('| - | 1.0000 | 1.0000 |', format_slice_table(result))

    def test_cli_calibration_test_overlap_rejected(self):
        spec = importlib.util.spec_from_file_location("evaluate_predictions", ROOT / 'scripts/evaluate_predictions.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            test, calibration = Path(temp)/'test.csv', Path(temp)/'calibration.csv'
            test.write_text('id,label,score\na,0,0.1\nb,1,0.4\n')
            calibration.write_text('id,label,score\na,0,0.2\nc,1,0.3\n')
            with self.assertRaises(ValueError):
                module.evaluate_files(test, calibration)
            calibration.write_text('id,label,score\nc,0,0.2\nd,1,0.3\n')
            result = module.evaluate_files(test, calibration)
            self.assertEqual(result['metrics']['threshold'], .3)
            self.assertEqual(result['metrics']['f1'], 1)


class ArtifactIntegrityTests(unittest.TestCase):
    def test_fingerprint_has_unambiguous_field_boundaries(self):
        a = [{'img': 'a', 'x': 'ab', 'y': 'c'}]
        b = [{'img': 'a', 'x': 'a', 'y': 'bc'}]
        self.assertNotEqual(dataset_fingerprint(a, ('img', 'x', 'y')), dataset_fingerprint(b, ('img', 'x', 'y')))

    def test_duplicate_id_record_order_does_not_change_fingerprint(self):
        rows = [{'img': 'a', 'gemini_caption': 'first'}, {'img': 'a', 'gemini_caption': 'second'}]
        self.assertEqual(dataset_fingerprint(rows), dataset_fingerprint(rows[::-1]))

    def test_concurrent_atomic_writes_leave_one_complete_json(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'result.json'
            payloads = [{'writer': i, 'text': 'ö'*100} for i in range(12)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda payload: atomic_write_json(path, payload), payloads))
            self.assertIn(json.loads(path.read_text(encoding="utf-8")), payloads)
            self.assertEqual(list(Path(temp).glob('*.tmp')), [])

    def test_transient_windows_conflict_retries_replace(self):
        from src.utils.hashing import _replace_json
        for code in (5, 32):
            error = PermissionError("busy")
            error.winerror = code
            with self.subTest(code=code), patch(
                "src.utils.hashing.os.replace", side_effect=[error, None]
            ) as replace, patch("src.utils.hashing.time.sleep") as sleep:
                _replace_json("temporary", "final")
                self.assertEqual(replace.call_count, 2)
                sleep.assert_called_once()

    def test_persistent_conflict_preserves_destination_and_cleans_up(self):
        error = PermissionError("locked")
        error.winerror = 32
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "result.json"
            atomic_write_json(path, {"previous": True})
            with patch("src.utils.hashing.os.replace", side_effect=error) as replace, \
                    patch("src.utils.hashing.time.sleep") as sleep:
                with self.assertRaises(PermissionError):
                    atomic_write_json(path, {"new": True})
                self.assertEqual(replace.call_count, 6)
                self.assertEqual(sleep.call_count, 5)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"previous": True})
            self.assertEqual(list(Path(temp).glob("*.tmp")), [])

    def test_unrelated_permission_error_propagates_immediately(self):
        from src.utils.hashing import _replace_json
        with patch("src.utils.hashing.os.replace", side_effect=PermissionError("denied")), \
                patch("src.utils.hashing.time.sleep") as sleep:
            with self.assertRaises(PermissionError):
                _replace_json("temporary", "final")
            sleep.assert_not_called()

    def test_invalid_json_does_not_replace_previous_artifact(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'result.json'
            atomic_write_json(path, {'ok': True})
            with self.assertRaises(ValueError):
                atomic_write_json(path, {'value': float('nan')})
            self.assertEqual(json.loads(path.read_text()), {'ok': True})

    def test_legacy_image_key_handles_windows_separators(self):
        self.assertEqual(image_cache_key(r'C:\images\image.png'), 'image')


if __name__ == '__main__':
    unittest.main()
