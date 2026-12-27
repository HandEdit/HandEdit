"""Protocol and input checks, using deterministic stubs in place of model downloads."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from PIL import Image

from handedit_eval.manifest import read_manifest_jsonl
from handedit_eval.metrics.handedit import (
    HandEditMetricConfig, HandEditMetricEngine, IdentityScorer, ReferenceView,
)
from handedit_eval.metrics.vlm import OpenAIJudge, masked_scores, merge_vlm_fields
from handedit_eval.runner import EvalConfig, EvalRunner
from handedit_eval.summary import summarize_dataframe


class MaskedMetrics(unittest.TestCase):
    def setUp(self):
        self.engine = HandEditMetricEngine.__new__(HandEditMetricEngine)
        self.engine.config = HandEditMetricConfig(contact_band_width_px=1)
        self.engine.shape_encoder = Mock()
        self.engine.shape_encoder.encode.return_value = np.array([1., 0.])
        self.engine.identity_scorer = IdentityScorer.__new__(IdentityScorer)
        self.engine.identity_scorer.image_cache = {}
        self.engine.identity_scorer.encode_image = Mock(return_value=np.array([1., 0.]))
        self.engine.lpips_engine = Mock(return_value=1.2)
        self.img = np.ones((64, 64, 3), dtype=np.float32)
        self.roi = np.zeros((64, 64), dtype=np.uint8)
        self.roi[12:24, 12:24] = 1
        self.robot = self.roi.copy()
        self.robot[:16] = 0
        obj = np.zeros_like(self.roi)
        obj[16:24, 22:32] = 1
        self.args = dict(src_image=self.img, pred_image=self.img, gt_image=self.img,
                         roi_mask=self.roi, object_mask=obj, test_mask=self.robot,
                         gt_mask=self.robot, target_reference_views=[
                             ReferenceView("view", self.img, self.robot)])

    def test_masked_inputs_and_unclipped_interaction(self):
        result = self.engine.compute(**self.args)
        for call in self.engine.shape_encoder.encode.call_args_list:
            np.testing.assert_array_equal(call.args[0], self.img * self.roi[..., None])
        for call in self.engine.identity_scorer.encode_image.call_args_list:
            np.testing.assert_array_equal(call.args[0], self.img * self.robot[..., None])
        for image in self.engine.lpips_engine.call_args.args:
            self.assertEqual(image.shape, self.img.shape)
            self.assertFalse(image[self.roi > 0].any())
            self.assertTrue(image[20, 32].all())
            self.assertFalse(image[20, 33].any())
            self.assertFalse(image[0, 0].any())
        self.assertAlmostEqual(result["Interaction"], -0.2)
        self.assertAlmostEqual(result["Fidelity-ID"], 1)

    def test_no_substitute_for_absent_inputs(self):
        self.args.update(object_mask=None, target_reference_views=[])
        result = self.engine.compute(**self.args)
        self.assertTrue(math.isnan(result["Interaction"]))
        self.assertTrue(math.isnan(result["Fidelity-ID"]))
        self.assertTrue(math.isnan(result["Fidelity"]))
        self.assertEqual(result["Fidelity-ID-lab"], 1.)
        self.engine.lpips_engine.assert_not_called()

    def test_no_recentering_or_empty_intersection(self):
        self.args.update(gt_mask=np.roll(self.robot, 23, axis=0))
        result = self.engine.compute(**self.args)
        self.assertTrue(math.isnan(result["Fidelity-ID-lab"]))
        self.assertTrue(math.isnan(result["Fidelity-ID"]))
        self.args.update(roi_mask=np.zeros_like(self.roi))
        self.assertEqual(self.engine.compute(**self.args)["roi_status"], "empty_or_invalid")

    def test_aligned_color_and_best_view(self):
        self.args["gt_image"] = self.img * 0
        self.args["target_reference_views"].append(ReferenceView("other", self.img, self.robot))
        self.engine.identity_scorer.encode_image.side_effect = [
            np.array([1., 0.]), np.array([-1., 0.]), np.array([1., 0.])]
        result = self.engine.compute(**self.args)
        self.assertEqual(result["Fidelity-ID-best-ref"], "other")
        self.assertAlmostEqual(result["Fidelity-ID-lab"], math.exp(-100 / 25), places=5)
        self.assertAlmostEqual(result["Fidelity-ID"], (1 + math.exp(-4)) / 2, places=5)

    def test_crop_protocol_can_be_selected(self):
        self.engine.config = HandEditMetricConfig(protocol="crop")
        self.args.update(object_mask=None)
        result = self.engine.compute(**self.args)
        self.assertEqual(result["Interaction"], 0)
        self.assertEqual(self.engine.shape_encoder.encode.call_args.args[0].shape[:2], (28, 28))


class JudgmentAndRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.image = str(Path(self.tmp.name) / "example.png")
        Image.new("RGB", (64, 64), "white").save(self.image)
        self.sc = dict(robotness=5, target_embodiment_match=5, interaction_preservation=4,
                       scene_preservation=5, target_choice_correct=False)
        self.pq = dict(naturalness=3, artifact_absence=4, local_coherence=5)

    def test_judge_inputs_and_no_match_cap(self):
        judge = OpenAIJudge.__new__(OpenAIJudge)
        judge.protocol, judge.sleep = "masked", 0
        judge._chat = Mock(side_effect=[json.dumps(self.sc), json.dumps(self.pq)])
        row = judge.score_one("item", self.image, self.image, "replace", self.image,
                              hard_negative_ref_paths=[self.image])
        self.assertEqual(row["SC"], 0.75)
        self.assertEqual(row["PQ"], 0.5)
        self.assertAlmostEqual(row["VLM"], math.sqrt(.375))
        counts = [sum(part["type"] == "image_url" for part in c.args[0])
                  for c in judge._chat.call_args_list]
        self.assertEqual(counts, [3, 1])

    def test_valid_sets_and_cache_recalculation(self):
        bad = masked_scores(dict(self.sc, **self.pq, robotness=6, VLM=1))
        self.assertNotIn("VLM", bad)
        self.assertNotIn("SC", bad)
        self.assertEqual(bad["PQ"], 0.5)
        rows = [merge_vlm_fields({"protocol": "masked"}, dict(judge_mode="masked", **raw))
                for raw in (self.sc, self.pq, dict(self.sc, **self.pq, VLM=1))]
        df = pd.DataFrame(rows).assign(dataset="d", task="t")
        summary = summarize_dataframe(df, ["dataset", "task"], ["VLM-SC", "VLM-PQ", "VLM"]).iloc[0]
        self.assertEqual([summary[k] for k in ["VLM-SC_n", "VLM-PQ_n", "VLM_n", "VLM_intersection_n"]],
                         [2, 2, 1, 1])
        self.assertAlmostEqual(summary["VLM_mean"], math.sqrt(.375))
        with self.assertRaises(ValueError):
            merge_vlm_fields({"protocol": "masked"}, {"SC": 1, "PQ": 1})

    def test_retry_only_failed_axis_and_merge(self):
        judge = OpenAIJudge.__new__(OpenAIJudge)
        judge.protocol, judge.sleep = "masked", 0
        judge._chat = Mock(side_effect=[TimeoutError(), json.dumps(self.pq), json.dumps(self.sc)])
        cache = str(Path(self.tmp.name) / "cache.jsonl")
        config = EvalConfig(compute_embodied=False, compute_fid=False,
                            vlm_mode="online", vlm_cache_jsonl=cache)
        rows = [dict(id="x", src_path=self.image, pred_path=self.image, instruction="replace",
                     urdf_ref_path=self.image)]
        with patch("handedit_eval.runner.LPIPSEngine"), patch("handedit_eval.runner.OpenAIJudge", return_value=judge):
            for mode in ("online", "online", "online", "merge"):
                config.vlm_mode, config.vlm_offline_jsonl = mode, cache
                EvalRunner(config).run(rows, self.tmp.name)
        self.assertEqual(judge._chat.call_count, 3)
        saved = [json.loads(s) for s in Path(cache).read_text().splitlines()]
        self.assertEqual(len(saved), 2)
        self.assertEqual(saved[0]["SC_status"], "TimeoutError")
        self.assertEqual(saved[0]["PQ"], saved[1]["PQ"])
        merged = json.loads((Path(self.tmp.name) / "metrics/per_sample.jsonl").read_text())
        self.assertNotIn("SC_status", merged)
        self.assertAlmostEqual(merged["VLM"], math.sqrt(.375))

    def test_empty_background_is_undefined(self):
        sample = dict(src_path=self.image, pred_path=self.image, gt_path=self.image,
                      human_mask_path=self.image, robot_mask_path=self.image,
                      contact_mask_path=self.image)
        row = EvalRunner(EvalConfig())._evaluate_one(sample, Mock(return_value=0.), None, {})
        self.assertEqual(row["object_mask_path"], "")
        self.assertTrue(math.isnan(row["BG-LPIPS"]))
        self.assertTrue(math.isnan(row["BG-SSIM"]))
        self.assertEqual(row["bg_status"], "missing_or_empty_background")

    def test_example_bank_and_instructions(self):
        rows = read_manifest_jsonl(Path(__file__).resolve().parents[1] / "examples/manifest.example.jsonl")
        self.assertEqual({r["replacement_scope"] for r in rows}, {"hand-arm", "hand-only"})
        for row in rows:
            self.assertIn(row["target_name"], row["instruction"])
            self.assertEqual(len(row["urdf_ref_paths"]), len(row["urdf_mask_paths"]))

    def test_fixed_reference_bank(self):
        sample = dict(target_name="Shadow Hand", urdf_ref_paths=[self.image], urdf_mask_paths=[self.image])
        runner = EvalRunner(EvalConfig())
        bank = runner._build_target_reference_bank([sample, sample])
        self.assertEqual(len(runner._reference_views_for_sample(sample, bank)), 1)
        self.assertFalse(runner._reference_views_for_sample(dict(sample, urdf_mask_paths=[]), bank))
        with self.assertRaisesRegex(ValueError, "Inconsistent ordered"):
            runner._build_target_reference_bank([sample, dict(sample, urdf_mask_paths=["changed.png"])])

    def test_runner_groups_cache_masks_and_fid(self):
        runner = EvalRunner(EvalConfig(compute_embodied=False))
        self.assertEqual(runner._first_path('["mask.png"]'), "mask.png")
        rows = [dict(id="same", dataset="d", task="t", replacement_scope=t, pred_path=self.image,
                     src_path=self.image, gt_path=self.image, gt_mask_path=self.image)
                for t in ("hand-arm", "hand-only")]
        self.assertNotEqual(*[runner._judge_key(r) for r in rows])
        with patch("handedit_eval.runner.LPIPSEngine") as engine, \
                patch("handedit_eval.runner.HandEditMetricEngine") as embodied, \
                patch.object(runner, "_compute_fid", side_effect=[{"Full-FID": 1}, {"Full-FID": 2}]):
            engine.return_value.return_value = 0.3
            runner.run(rows, self.tmp.name)
            embodied.assert_not_called()
        directory = Path(self.tmp.name) / "metrics"
        summary = json.loads((directory / "summary.json").read_text())
        self.assertEqual(summary["d/t/hand-arm"]["Full-FID"], 1)
        self.assertEqual(summary["d/t/hand-only"]["Full-FID"], 2)
        self.assertEqual(summary["d/t/hand-only"]["ROI-LPIPS_n"], 0)
        self.assertEqual(summary["d/t/hand-only"]["Full-LPIPS_n"], 1)
        self.assertIsNone(summary["d/t/hand-only"]["ROI-LPIPS_mean"])
        self.assertEqual(summary["_meta"]["shape_model_name"], runner.config.shape_model_name)
        self.assertEqual(summary["_meta"]["fid_max_items"], 0)


if __name__ == "__main__":
    unittest.main()
