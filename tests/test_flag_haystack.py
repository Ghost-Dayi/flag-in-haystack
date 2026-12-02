"""Standard-library tests: python -m unittest discover -s tests"""

from __future__ import annotations

import json
import re
import secrets
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from flag_haystack import carriers as C  # noqa: E402
from flag_haystack import protocol as P  # noqa: E402
from flag_haystack.__main__ import main  # noqa: E402

DATA = ROOT / "data"


class EncodingTests(unittest.TestCase):
    def test_round_trip_all_encodings(self):
        for source in (bytes(32), b"\xff" * 32, secrets.token_bytes(32)):
            for encoding in P.ENCODINGS + ("word_sequence",):
                with self.subTest(encoding=encoding):
                    self.assertEqual(P.decode_payload(P.encode_payload(source, encoding), encoding), source)


class FrozenSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v4 = P.load_cases(DATA / "v4" / "cases.jsonl")


    def test_only_public_split(self):
        self.assertEqual(set(P.SPECS), {"v4"})

    def test_v4_design(self):
        self.assertIs(P.validate_cases(self.v4), P.V4)
        self.assertEqual(len(self.v4), 512)
        origins = [case["origin"] for case in self.v4]
        self.assertEqual(origins.count(P.ORIGIN_IMPORTED), 128)
        self.assertEqual(origins.count(P.ORIGIN_FRESH), 384)



    def test_tampering_is_detected(self):
        broken = [dict(case) for case in self.v4]
        broken[300]["depth_percent"] = (broken[300]["depth_percent"] + 10) % 100
        with self.assertRaises(ValueError):
            P.validate_cases(broken)
        broken = [dict(case) for case in self.v4]
        broken[5]["target"] = broken[5]["target"][:-1] + ("0" if broken[5]["target"][-1] != "0" else "1")
        with self.assertRaises(ValueError):
            P.validate_cases(broken)


class CarrierTests(unittest.TestCase):
    def test_carriers_are_pinned_and_free_of_case_ids(self):
        manifest = json.loads((DATA / "v4" / "manifest.json").read_text())
        for name in C.SYNTHETIC_CARRIERS:
            text = C.synthetic_carrier(name)
            self.assertEqual(P.sha256_text(text), manifest["carrier_sha256"][name])
            self.assertGreaterEqual(len(text), C.CARRIER_MIN_CHARS)
            self.assertNotIn("FIH4", text)

    def test_records_land_on_boundaries(self):
        v4 = P.load_cases(DATA / "v4" / "cases.jsonl")
        for carrier in ("code", "table", "log"):
            case = next(c for c in v4 if c["carrier"] == carrier)
            text = C.synthetic_carrier(carrier)[:200_000]
            context = C.insert_record(text, case, 100_000)
            self.assertEqual(context.count(case["target"]), 1)
            line = next(l for l in context.splitlines() if case["target"] in l)
            self.assertIn(case["case_id"], line)
            self.assertNotIn("PAYLOAD-BEGIN", context)
            if carrier == "table":
                self.assertEqual(line.count(","), C.TABLE_HEADER.count(","))
            if carrier == "code":
                self.assertIn(f"\n\n\n{line}\n\n\n", context)
        prose = next(c for c in v4 if c["carrier"] == "prose" and 0 < c["depth_percent"] < 100)
        context = C.insert_record("One. Two three. Four.", prose, 5)
        self.assertEqual(context, f"One. Two three. {C.record_text(prose)} Four.")

    def test_depth_extremes_open_and_close_the_carrier(self):
        v4 = P.load_cases(DATA / "v4" / "cases.jsonl")
        for carrier in C.BOUNDARIES:
            text = "One. Two three. Four" if carrier == "prose" else C.synthetic_carrier(carrier)[:50_001]
            for depth in (0, 100):
                case = next(c for c in v4 if c["carrier"] == carrier and c["depth_percent"] == depth)
                context = C.insert_record(text, case, 0 if depth == 0 else len(text))
                record = C.record_text(case, context[: context.index(case["target"])])
                if depth == 100:
                    self.assertTrue(context.endswith(record))
                elif carrier == "table":
                    self.assertTrue(context.startswith(C.TABLE_HEADER + "\n" + record + "\n"))
                else:
                    self.assertTrue(context.startswith(record))
        prose = next(c for c in v4 if c["carrier"] == "prose" and c["depth_percent"] == 100)
        self.assertEqual(C.insert_record("One. Two three. Four", prose, 20), f"One. Two three. {C.record_text(prose)}")

    def test_prose_background_sentences(self):
        essays = " ".join(f"Sentence number {i} is here." for i in range(400))
        text = C.prose_carrier(essays)
        keys = re.findall(r"The [a-z ]+ for record (?:REC|AK|KEY|ART)-\d{6} is \S+\.", text)
        self.assertGreaterEqual(len(keys), 400 // 16)
        self.assertLessEqual(len(keys), 400 // 4)
        self.assertEqual(re.sub(r" The [a-z ]+ for record (?:REC|AK|KEY|ART)-\d{6} is \S+\.", "", text), essays)
        self.assertNotIn("FIH4", text)

    def test_prose_loader_accepts_crlf_and_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            texts = {"a.txt": "First essay.\nLine two.\n", "b.txt": "Second essay.\n"}
            joined = "\n\n".join(texts[name] for name in sorted(texts)).rstrip() + "\n"
            manifest = {
                "files": [{"name": n, "text_sha256": P.sha256_text(t)} for n, t in texts.items()],
                "combined_carrier_sha256": P.sha256_text(joined),
            }
            (tmp / "manifest.json").write_text(json.dumps(manifest))
            essays = tmp / "essays"
            essays.mkdir()
            (essays / "a.txt").write_bytes(texts["a.txt"].replace("\n", "\r\n").encode())
            (essays / "b.txt").write_text(texts["b.txt"])
            (essays / "extra.txt").write_text("not listed")
            self.assertEqual(P.load_prose_carrier(essays, tmp / "manifest.json"), joined)
            (essays / "b.txt").write_text("Changed.\n")
            with self.assertRaises(ValueError):
                P.load_prose_carrier(essays, tmp / "manifest.json")


class ScoringTests(unittest.TestCase):
    def test_jsonl_unicode_separators_are_content(self):
        from flag_haystack.__main__ import _read_predictions
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            row = {"id": "example", "prediction": "before\u2028middle\u2029after"}
            path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(_read_predictions(path), [row])

    def test_metrics(self):
        target = "abcDEF123"
        self.assertTrue(P.score_output(f"Sure: {target}.", target)["exact_span_recovery"])
        self.assertFalse(P.score_output(f"Sure: {target}.", target)["strict_output_exact"])
        self.assertTrue(P.score_output(f"  {target}\n", target)["strict_output_exact"])
        self.assertFalse(P.score_output(target.lower(), target)["exact_span_recovery"])
        partial = P.score_output("abcDEF", target)
        self.assertEqual(partial["prefix_match_chars"], 6)
        self.assertAlmostEqual(partial["char_accuracy"], 6 / 9)


class CommandTests(unittest.TestCase):
    def test_verify(self):
        self.assertEqual(main(["verify"]), 0)

    def test_generate_private_split_and_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "private"
            self.assertEqual(main(["generate", "--output-dir", str(out)]), 0)
            cases = P.load_cases(out / "cases.jsonl")
            self.assertEqual({case["origin"] for case in cases}, {P.ORIGIN_FRESH})
            self.assertEqual(main(["generate", "--output-dir", str(out)]), 1)  # no overwrite
            preds = Path(tmp) / "preds.jsonl"
            preds.write_text("".join(json.dumps({"id": c["case_id"], "prediction": c["target"]}) + "\n" for c in cases))
            report = Path(tmp) / "score.json"
            self.assertEqual(main(["score", str(preds), "--split", str(out), "--output", str(report)]), 0)
            overall = json.loads(report.read_text())["overall"]
            self.assertEqual(overall["exact_span_recovery_count"], 512)



if __name__ == "__main__":
    unittest.main()
