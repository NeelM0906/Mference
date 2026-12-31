"""Keep the public tour and privacy guide aligned with the Mac download."""
from html.parser import HTMLParser
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"


class Tour(HTMLParser):
    def __init__(self):
        super().__init__()
        self.shots = []
        self.icons = []
        self.section = None
        self.text = {"front": [], "home": [], "offline": [], "outgoing": [], "questions": [], "get-started": []}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img" and "data-feature" in attrs:
            self.shots.append(attrs)
        if "data-icon" in attrs:
            self.icons.append(attrs["data-icon"])
        if tag == "section" and attrs.get("id") in self.text:
            self.section = attrs["id"]

    def handle_data(self, data):
        if self.section:
            self.text[self.section].append(data)

    def handle_endtag(self, tag):
        if tag == "section":
            self.section = None

    def copy(self, section):
        return " ".join("".join(self.text[section]).lower().split())


class SiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tour = Tour()
        cls.tour.feed((SITE / "index.html").read_text(encoding="utf-8"))
        cls.tour.close()

    def test_sparkle_feed_has_release_metadata(self):
        sparkle = "{http://www.andymatuschak.org/xml-namespaces/sparkle}"
        items = ET.parse(SITE / "appcast.xml").findall("./channel/item")
        self.assertTrue(items, "Sparkle needs at least one release")
        builds = []
        for item in items:
            with self.subTest(title=item.findtext("title")):
                builds.append(int(item.findtext(sparkle + "version")))
                for field in ("shortVersionString", "minimumSystemVersion", "hardwareRequirements"):
                    self.assertTrue(item.findtext(sparkle + field, "").strip(), field)
                enclosure = item.find("enclosure")
                self.assertIsNotNone(enclosure)
                self.assertTrue(enclosure.get("url", "").startswith("https://"))
                self.assertGreater(int(enclosure.get("length", "0")), 0)
                self.assertTrue(enclosure.get(sparkle + "edSignature", "").strip())
        self.assertEqual(builds, sorted(set(builds), reverse=True), "List each build once, newest first")

    def test_download_requirements_include_eight_gb_macs(self):
        for section in ("front", "home"):
            with self.subTest(section=section):
                self.assertIn("8 gb+ memory", self.tour.copy(section))
        setup = self.tour.copy("get-started")
        self.assertIn("at least 8 gb", setup)
        self.assertIn("pico", setup)

    def test_download_features_have_a_tour_stop(self):
        names = [shot["data-feature"] for shot in self.tour.shots]
        for feature in ("Skills", "Browser", "Unpay", "Connections"):
            self.assertIn(feature, names)
        self.assertEqual(len(names), len(set(names)))
        self.assertCountEqual(names, self.tour.icons)
        for shot in self.tour.shots:
            with self.subTest(feature=shot["data-feature"]):
                self.assertTrue(shot["data-caption"].strip())
                self.assertTrue(shot["alt"].strip())
                path = SITE / shot["src"].split("?")[0]
                self.assertEqual(path.read_bytes()[8:12], b"WEBP")

    def test_privacy_guide_covers_outgoing_requests(self):
        # Check rendered copy separately from screenshot descriptions.
        offline = self.tour.copy("offline")
        questions = self.tour.copy("questions")
        for topic in ("browse", "mcp tools", "text from your chat"):
            with self.subTest(offline=topic):
                self.assertIn(topic, offline)
        for topic in ("form entries", "connected tools", "unsubscribe", "sensitive"):
            with self.subTest(questions=topic):
                self.assertIn(topic, questions)

    def test_source_build_keeps_the_downloads_privacy_checks(self):
        outgoing = self.tour.copy("outgoing")
        self.assertIn("checks outgoing requests", outgoing)
        self.assertIn("can miss sensitive text", outgoing)
        self.assertNotRegex(outgoing, r"builds from main (?:don['’]t|do not) run these checks")
        instructions = self.tour.copy("get-started")
        self.assertIn("outgoing privacy checks", instructions)
        self.assertNotIn("use the 0.5.0 download", instructions)


if __name__ == "__main__":
    unittest.main()
