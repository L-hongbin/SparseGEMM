"""Run from the OmniDocBench directory with the v1.5 HTML-only table labels."""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from utils import extract, match

original = match.get_gt_pred_lines
original_tables = extract.extract_html_table


def extract_closed_tables(text):
    # The evaluator only emits a table when it consumes a literal </table>.
    # Without one, recursing on every unmatched opener cannot yield a match.
    if "</table>" not in text:
        return [], []
    return original_tables(text)


def table_labels(gt_mix, pred_dataset_mix, line_type):
    # v1.5 has no LaTeX table labels. Use its HTML string for assignment.
    # The official evaluator resets LaTeX-only table predictions to empty.
    if line_type == "latex_table":
        gt_mix = [
            (
                dict(item, latex=item["html"])
                if "latex" not in item and "html" in item
                else item
            )
            for item in gt_mix
        ]
    return original(gt_mix, pred_dataset_mix, line_type)


match.get_gt_pred_lines = table_labels
extract.extract_html_table = extract_closed_tables
runpy.run_path("pdf_validation.py", run_name="__main__")
