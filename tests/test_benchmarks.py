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
            presentation = ET.fromstring(z.read("ppt/presentation.xml"))
            relations = ET.fromstring(z.read("ppt/_rels/presentation.xml.rels"))
            targets = {rel.attrib["Id"]: rel.attrib["Target"] for rel in relations}
            ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
            slides = []
            for ref in presentation.findall("./{*}sldIdLst/{*}sldId"):
                target = targets[ref.attrib[f"{{{ns}}}id"]]
                package_path = target.lstrip("/") if target.startswith("/") else "ppt/" + target
                slides.append(ET.fromstring(z.read(package_path)))
            self.assertEqual(len(slides), 13)
            for index in (1, 6):
                architecture = slides[index - 1]
                self.assertGreaterEqual(len(architecture.findall(".//{*}cxnSp")), 5)
                boundaries = [
                    n for n in architecture.findall(".//{*}cNvPr")
                    if n.get("name", "").startswith("系统边界 ")
                ]
                self.assertEqual(len(boundaries), 3)
            for index in (3, 5, 8, 10):
                self.assertTrue(slides[index - 1].findall(".//{*}tbl"))
            self.assertEqual(len(slides[8].findall(".//{*}chart")), 2)
            for slide in slides[10:]:
                self.assertTrue(
                    slide.findall(".//{*}chart")
                    or slide.findall(".//{*}tbl")
                    or slide.findall(".//{*}custGeom")
                )
            notes = [
                ET.fromstring(z.read(name))
                for name in z.namelist()
                if name.startswith("ppt/notesSlides/notesSlide") and name.endswith(".xml")
            ]
            self.assertEqual(len(notes), len(slides))
            for note in notes:
                text = "".join(node.text or "" for node in note.findall(".//{*}t"))
                self.assertGreater(len(text), 80)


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
