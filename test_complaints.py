import io
import unittest
from datetime import date

from complaints import Record, read_sample


class SampleTests(unittest.TestCase):
    def test_filters_missing_and_duplicate_narratives(self):
        stream = io.StringIO(
            "Consumer complaint narrative,Product,Issue,Date received,Company\n"
            "Duplicate fee,Credit card,Unexpected fee,2024-01-01,Hidden\n"
            "duplicate  fee,Credit card,Unexpected fee,2024-02-01,Hidden\n"
            ",Credit card,Unexpected fee,2024-03-01,Hidden\n"
        )
        self.assertEqual(
            read_sample(stream),
            [Record("Duplicate fee", "Credit card", "Unexpected fee", date(2024, 1, 1))],
        )

    def test_rejects_non_cfpb_csv(self):
        with self.assertRaisesRegex(ValueError, "columns"):
            read_sample(io.StringIO("other\nexample\n"))
