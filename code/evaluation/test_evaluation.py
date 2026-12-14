"""Synthetic checks for scoring semantics and reference coverage."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.evaluate import evaluate_rows, prepare_rows
from evaluation.qa_metrics import TemplateMatcher, qa_em_score, qa_f1_score
from evaluation.slt_metrics import corpus_rouge_l, prepare_slt_metric_texts


class EvaluationTests(unittest.TestCase):
    def test_reference_join_uses_identity_not_row_order(self):
        refs = [dict(video_id="a", pattern_id=1, answer="one", split="test"),
                dict(video_id="b", pattern_id=2, answer="two", split="test")]
        preds = [dict(video_id="b", pattern_id=2, prediction="TWO"),
                 dict(video_id="a", pattern_id=1, prediction="")]
        rows = prepare_rows(preds, "phoenix", refs, "test")
        self.assertEqual([row["prediction"] for row in rows], ["", "TWO"])
        self.assertEqual(evaluate_rows(rows, "phoenix")["overall_rouge_l"], 50.0)

    def test_missing_extra_duplicate_predictions_fail(self):
        refs = [dict(video_id="a", pattern_id=1, answer="one")]
        valid = dict(video_id="a", pattern_id=1, prediction="one")
        for preds in ([dict(video_id="b", pattern_id=1, prediction="one")],
                      [valid, valid], []):
            with self.subTest(preds=preds), self.assertRaises(ValueError):
                prepare_rows(preds, "phoenix", refs)

    def test_references_and_predictions_cannot_override_gold(self):
        refs = [dict(qa_id="q", video_id="a", pattern_id=1, answer="one")]
        pred = dict(qa_id="q", video_id="a", pattern_id=1, answer_gt="wrong", prediction="one")
        with self.assertRaisesRegex(ValueError, "differs from reference"):
            prepare_rows([pred], "phoenix", refs)

    def test_invalid_references_and_mixed_splits_fail(self):
        for reference in ("", " ", 123, None):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                prepare_rows([dict(video_id="a", pattern_id=1, answer_gt=reference,
                                   answer_pred="")], "csl")
        with self.assertRaisesRegex(ValueError, "Mixed evaluation splits"):
            prepare_rows([dict(video_id="a", pattern_id=1, answer_gt="x", answer_pred="x", split="dev"),
                          dict(video_id="b", pattern_id=1, answer_gt="x", answer_pred="x", split="test")], "csl")

    def test_qa_id_supports_repeated_video_pattern(self):
        refs = [dict(qa_id="q1", video_id="a", pattern_id=1, answer="one"),
                dict(qa_id="q2", video_id="a", pattern_id=1, answer="two")]
        rows = prepare_rows([dict(qa_id="q2", prediction="two"),
                             dict(qa_id="q1", prediction="one")], "phoenix", refs)
        self.assertEqual(len(rows), 2)

    def test_legacy_normalization_and_chinese_tokenization(self):
        self.assertEqual(qa_em_score("HELLO!", "hello"), 1.0)
        self.assertAlmostEqual(qa_f1_score("a a b", "a b b"), 2 / 3)
        refs, hyps = prepare_slt_metric_texts({"dataset": "csl"}, ["今天下雨"], ["今天"])
        self.assertAlmostEqual(corpus_rouge_l(refs, hyps), 200 / 3)

    def test_legacy_categories_keep_all_examples(self):
        preds = [dict(video_id="a", pattern_id=1, lang="en",
                      answer_gt="The first gloss is SUN.", answer_pred="The first gloss is SUN."),
                 dict(video_id="b", pattern_id=30, lang="en",
                      answer_gt='The gloss sequence of this video is "SUN RAIN".',
                      answer_pred='The gloss sequence of this video is "SUN".')]
        metrics = evaluate_rows(prepare_rows(preds, "phoenix"), "phoenix", category_metrics=True)
        self.assertEqual(metrics["signqa_structured_score"], 100.0)
        self.assertEqual(metrics["signqa_cslr_wer"], 50.0)
        self.assertEqual(metrics["signqa_score"], 75.0)
        self.assertEqual(metrics["count"], 2)

    def test_bleurt_is_required_for_legacy_translation(self):
        rows = prepare_rows([dict(video_id="a", pattern_id=29,
                                 answer_gt="It rains.", answer_pred="It rains.")], "phoenix")
        with self.assertRaisesRegex(ValueError, "requires --bleurt-checkpoint"):
            evaluate_rows(rows, "phoenix", category_metrics=True)

    def test_legacy_bleurt_keeps_raw_scale_in_composite(self):
        rows = prepare_rows([
            dict(video_id="a", pattern_id=1, lang="en", answer_gt="The first gloss is SUN.",
                 answer_pred="The first gloss is SUN."),
            dict(video_id="b", pattern_id=29, lang="en", answer_gt='The meaning of this signing is "It rains".',
                 answer_pred='The meaning of this signing is "It rains".'),
        ], "phoenix")
        with patch("evaluation.evaluate.bleurt_subprocess", return_value=0.7):
            metrics = evaluate_rows(rows, "phoenix", category_metrics=True,
                                    bleurt_checkpoint="synthetic-mocked-checkpoint")
        self.assertEqual(metrics["signqa_slt_score"], 0.7)
        self.assertEqual(metrics["overall_bleurt"], 0.7)
        self.assertAlmostEqual(metrics["signqa_score"], 50.35)

    def test_overall_does_not_drop_nonlegacy_patterns(self):
        rows = prepare_rows([dict(video_id="a", pattern_id=101, answer_gt="one two three four",
                                  answer_pred="one two three four")], "phoenix")
        self.assertEqual(evaluate_rows(rows, "phoenix")["count"], 1)
        with self.assertRaisesRegex(ValueError, "pattern IDs 1"):
            evaluate_rows(rows, "phoenix", category_metrics=True)

    def test_answer_templates_contain_no_question_prompts(self):
        matcher = TemplateMatcher(Path(__file__).with_name("answer_templates.json"))
        self.assertTrue(matcher.patterns)
        self.assertTrue(all(set(pattern) <= {"id", "module", "answers"}
                            for pattern in matcher.config["patterns"]))


if __name__ == "__main__":
    unittest.main()
