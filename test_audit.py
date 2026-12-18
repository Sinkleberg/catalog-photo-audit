import io
import unittest

import numpy as np
from PIL import Image

from art import identity, product
from audit import DIM, decisions, features, read_tag
from grade import evaluate, negative_controls


class AuditControls(unittest.TestCase):
    def test_recompressed_resized_tag_reads_from_pixels(self):
        with product(1, 3, 0, 50) as sample, io.BytesIO() as jpeg:
            sample.resize((350, 277)).save(jpeg, "JPEG", quality=33)
            jpeg.seek(0)
            with Image.open(jpeg) as reopened:
                self.assertEqual(read_tag(reopened), identity(1, 3))

    def test_cropped_and_damaged_tags_abstain(self):
        for failure in ("crop", "damage"):
            with self.subTest(failure=failure), product(2, 0, 0, 121, failure) as sample:
                self.assertIsNone(read_tag(sample))

    def test_zero_distance_for_identical_feature_arrays(self):
        array = np.full((2, 2, DIM), 0.7, dtype=np.float32)
        self.assertTrue(np.array_equal(features(array), np.zeros((2, 5), dtype=np.float32)))
        array[1, 1] = 0.4
        self.assertGreater(float(features(array)[1, 0]), 0.29)

    def test_identity_and_readability_take_precedence_over_model_score(self):
        requests = [{"case": str(i), "slot_sku": "47000"} for i in range(5)]
        signals = [(47000, 47001, 0), (47000, None, 0), (47001, 47000, 0), (47000, 47000, 0), (47000, 47000, 13)]
        output = decisions(requests, signals, np.array([9, 9, 9, 9, -3]), {"cutoff_logit": 0})
        self.assertEqual([item["decision"] for item in output], ["WRONG_PHOTO", "REVIEW", "REVIEW", "DUPLICATE", "KEEP"])

    def test_independent_checks_reject_unsafe_merge_and_population_loss(self):
        truth = [
            {"case": "one", "scenario": "size_variant", "expected": "WRONG_PHOTO"},
            {"case": "two", "scenario": "renamed", "expected": "DUPLICATE"},
        ]
        predictions = [
            {"case": "one", "decision": "WRONG_PHOTO", "baseline": "DUPLICATE"},
            {"case": "two", "decision": "DUPLICATE", "baseline": "DUPLICATE"},
        ]
        result = evaluate(truth, predictions)
        self.assertEqual(result["false_merges"], 0)
        self.assertEqual(result["baseline_false_merges"], 1)
        self.assertTrue(all(negative_controls(truth, predictions).values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
