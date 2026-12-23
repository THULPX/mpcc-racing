"""Offline checks for the small published benchmark and editable PowerPoint package."""

from pathlib import Path
import csv, json, math, statistics, unittest, zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PROJECT = json.loads((ROOT / "inputs.json").read_text(encoding="utf8"))["project"]


def read(name="runs"):
    with (ROOT / "benchmarks/v2" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class PublishedResults(unittest.TestCase):
    def test_presentation(self):
        decks = list((ROOT / "ppt").glob("*.pptx"))
        self.assertEqual(len(decks), 1)
        with zipfile.ZipFile(decks[0]) as z:
            self.assertIsNone(z.testzip())
            for i in range(1, 9):
                slide = ET.fromstring(z.read(f"ppt/slides/slide{i}.xml"))
                if i in (1, 4, 6):
                    self.assertEqual(len(slide.findall(".//{*}cxnSp")), 3)
                if i in (3, 5, 7, 8):
                    self.assertTrue(slide.findall(".//{*}tbl"))

    def test_results(self):
        rows = read()
        self.assertEqual(len(rows), 54)

        def group(mode):
            return [r for r in rows if r.get("mode") == mode]

        def avg(items, key):
            return statistics.mean(float(x[key]) for x in items)

        self.assertEqual(sum(int(r["finish"]) for r in group("preview")), 18)
        self.assertEqual(sum(int(r["breaches"]) for r in group("preview")), 0)
        self.assertLess(avg(group("preview"), "duration"), avg(group("MPCC"), "duration"))


if __name__ == "__main__":
    unittest.main()
