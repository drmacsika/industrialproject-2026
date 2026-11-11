"""Tests for suctionpeaks.sniff: recordings are recognised by their content, never by name or ending."""
import os
import random
import tempfile
import unittest

from suctionpeaks.sniff import sniff_recording, strip_ending

ROWS = "".join(f"{500 + i % 7},{600 + i % 11}\n" for i in range(40))


class SniffTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.cache = os.path.join(self.dir, "cache")
        os.makedirs(self.cache)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, data):
        p = os.path.join(self.dir, name)
        with open(p, "wb") as f:
            f.write(data.encode() if isinstance(data, str) else data)
        return p

    def sniff(self, p):
        return sniff_recording(p, self.cache)

    def test_csv_without_ending(self):
        kind, detail = self.sniff(self.write("high_1gr_1", "adc1,adc2\n" + ROWS))
        self.assertEqual(kind, "csv")
        self.assertIn("adc1,adc2", detail)

    def test_csv_with_upper_case_ending(self):
        self.assertEqual(self.sniff(self.write("REC.CSV", "ADC1,ADC2\n" + ROWS))[0], "csv")

    def test_byte_order_mark_and_crlf(self):
        data = b"\xef\xbb\xbf" + ("adc1,adc2\n" + ROWS).replace("\n", "\r\n").encode()
        self.assertEqual(self.sniff(self.write("bom.csv", data))[0], "csv")

    def test_other_header_is_unknown(self):
        kind, detail = self.sniff(self.write("other.csv", "time,value\n" + ROWS))
        self.assertEqual(kind, "unknown")
        self.assertIn('"time,value"', detail)

    def test_random_bytes_are_unknown(self):
        rnd = random.Random(1)
        kind, detail = self.sniff(self.write("noise.csv", bytes(rnd.randrange(256) for _ in range(1001))))
        self.assertEqual(kind, "unknown")
        self.assertIn("not readable text", detail)

    def test_empty_file_is_unknown(self):
        self.assertEqual(self.sniff(self.write("empty.csv", b"")), ("unknown", "empty file"))

    def test_binary_cache_with_sidecar_next_to_it(self):
        p = self.write("rec.i16", bytes(range(256)) * 16)
        self.write("rec.meta.json", "{}")
        self.assertEqual(self.sniff(p)[0], "cache")

    def test_binary_cache_with_sidecar_in_cache_folder(self):
        p = self.write("rec2", b"\x00\x01" * 2048)
        with open(os.path.join(self.cache, "rec2.blocks.npy"), "wb") as f:
            f.write(b"x")
        self.assertEqual(self.sniff(p)[0], "cache")

    def test_numpy_file_is_unknown_even_with_a_sidecar(self):
        import numpy as np

        p = os.path.join(self.dir, "rec.npy")
        np.save(p, np.zeros((100, 2), dtype=np.int16))
        self.write("rec.meta.json", "{}")
        kind, detail = self.sniff(p)
        self.assertEqual(kind, "unknown")
        self.assertIn("NumPy", detail)

    def test_binary_without_sidecar_is_unknown(self):
        kind, detail = self.sniff(self.write("lonely.i16", b"\x00\x01" * 2048))
        self.assertEqual(kind, "unknown")
        self.assertIn("sidecar", detail)

    def test_three_columns_is_unknown(self):
        kind, detail = self.sniff(self.write("three.csv", "adc1,adc2,adc3\n1,2,3\n4,5,6\n"))
        self.assertEqual(kind, "unknown")
        self.assertIn("3 comma-separated fields", detail)

    def test_three_number_columns_without_header_is_unknown(self):
        self.assertEqual(self.sniff(self.write("three2", "1,2,3\n4,5,6\n"))[0], "unknown")

    def test_numbers_without_header(self):
        self.assertEqual(self.sniff(self.write("nohead.txt", ROWS))[0], "csv-no-header")

    def test_bad_data_line_is_unknown(self):
        kind, detail = self.sniff(self.write("bad.csv", "adc1,adc2\n1,2\n3,x\n"))
        self.assertEqual(kind, "unknown")
        self.assertIn("line 3", detail)

    def test_number_out_of_range_is_unknown(self):
        self.assertEqual(self.sniff(self.write("big.csv", "adc1,adc2\n1,70000\n"))[0], "unknown")

    def test_header_only_is_unknown(self):
        self.assertEqual(self.sniff(self.write("head.csv", "adc1,adc2\n"))[0], "unknown")

    def test_reads_only_the_first_4_kb(self):
        # good lines first, then garbage after 4 KB: only the first 4 KB decide
        head = "adc1,adc2\n" + "500,600\n" * 600
        self.assertGreater(len(head), 4096)
        self.assertEqual(self.sniff(self.write("long", head.encode() + b"\x00\xff" * 100000))[0], "csv")

    def test_quote_of_first_line_is_at_most_60_characters(self):
        _, detail = self.sniff(self.write("wide.csv", "x" * 200 + "\n"))
        quoted = detail.split('"')[1]
        self.assertLessEqual(len(quoted), 63)          # 60 characters plus "..."

    def test_missing_file_is_unknown(self):
        self.assertEqual(self.sniff(os.path.join(self.dir, "nothing"))[0], "unknown")

    def test_strip_ending(self):
        self.assertEqual(strip_ending("data/1. LONG_suction_HIGH_CONC_4ml_(and_3_times_resuction).csv"),
                         "1. LONG_suction_HIGH_CONC_4ml_(and_3_times_resuction)")
        self.assertEqual(strip_ending("1. LONG_suction_HIGH_CONC_4ml_(and_3_times_resuction)"),
                         "1. LONG_suction_HIGH_CONC_4ml_(and_3_times_resuction)")
        self.assertEqual(strip_ending("high_1gr_1"), "high_1gr_1")
        self.assertEqual(strip_ending("high_1gr_1.CSV"), "high_1gr_1")
        self.assertEqual(strip_ending("rec.i16"), "rec")


if __name__ == "__main__":
    unittest.main()
