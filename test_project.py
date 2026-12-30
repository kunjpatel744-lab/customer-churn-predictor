import csv
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ProjectDataTests(unittest.TestCase):
    def test_dataset_shape_and_target(self):
        with (ROOT / "data" / "Telco-Customer-Churn.csv").open(
            newline="", encoding="utf-8"
        ) as csv_file:
            rows = list(csv.DictReader(csv_file))

        self.assertEqual(len(rows), 7043)
        self.assertEqual(len(rows[0]), 21)
        self.assertEqual(sum(row["Churn"] == "Yes" for row in rows), 1869)

    def test_total_charges_has_expected_blank_count(self):
        with (ROOT / "data" / "Telco-Customer-Churn.csv").open(
            newline="", encoding="utf-8"
        ) as csv_file:
            rows = list(csv.DictReader(csv_file))

        blank_count = sum(not row["TotalCharges"].strip() for row in rows)
        self.assertEqual(blank_count, 11)

    def test_notebook_and_images_exist(self):
        self.assertTrue((ROOT / "churn_analysis.ipynb").is_file())
        self.assertTrue((ROOT / "images" / "churn_by_category.png").is_file())
        self.assertTrue((ROOT / "images" / "feature_importance.png").is_file())

    def test_notebook_is_valid_json_and_has_code(self):
        with (ROOT / "churn_analysis.ipynb").open(encoding="utf-8") as notebook_file:
            notebook = json.load(notebook_file)

        code_cells = [
            cell for cell in notebook["cells"] if cell["cell_type"] == "code"
        ]
        self.assertGreaterEqual(len(code_cells), 1)


if __name__ == "__main__":
    unittest.main()
