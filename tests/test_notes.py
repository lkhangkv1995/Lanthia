import unittest

from lanthia.schemas import AnalysisConfig, finalize_plan, parse_note


class NoteTests(unittest.TestCase):
    def test_free_note_and_structured_categories(self):
        plan = parse_note("""species: human
tissue: colorectal tumor
allowed_labels: Tumor, CAF, Immune
Please consider batch effects in adata.obs.batch.
""", obs_columns=["batch"])
        self.assertEqual(plan.batch_key, "batch")
        self.assertEqual(plan.batch_mode, "review")
        self.assertEqual(plan.allowed_labels, ["Tumor", "CAF", "Immune"])
        self.assertEqual(plan.species, "human")

    def test_bracket_notation_and_batch_correction(self):
        plan = parse_note('Please correct batch effects in adata.obs["patient_id"].')
        self.assertEqual(plan.batch_key, "patient_id")
        self.assertEqual(plan.batch_mode, "harmony")

    def test_only_categories_free_form(self):
        plan = parse_note("I want you to only assign cells in these categories: T cell, B cell, CAF.")
        self.assertEqual(plan.allowed_labels, ["T cell", "B cell", "CAF"])

    def test_missing_batch_rejected(self):
        plan = parse_note("Consider batch in adata.obs.patient")
        with self.assertRaisesRegex(ValueError, "absent"):
            finalize_plan(plan, AnalysisConfig(), ["batch"])

    def test_config_takes_precedence_over_note(self):
        plan = parse_note("batch_key: wrong\nallowed_labels: CAF, Other")
        cfg = AnalysisConfig(batch_key="batch", allowed_labels=["Tumor", "CAF"])
        result = finalize_plan(plan, cfg, ["batch"])
        self.assertEqual(result.batch_key, "batch")
        self.assertEqual(result.allowed_labels, ["Tumor", "CAF"])

    def test_requires_batch_key_for_harmony(self):
        with self.assertRaisesRegex(ValueError, "batch_key"):
            finalize_plan(parse_note("batch_mode: harmony"), AnalysisConfig(), [])


if __name__ == "__main__":
    unittest.main()

