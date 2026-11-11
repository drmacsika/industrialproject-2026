"""Tests for the file opener and the cache: the content decides, never the ending, and a cache is reused only when it
is safe. Small synthetic recordings in temporary folders; the real data is never touched."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from suctionpeaks.io import BLOCK, RecordingError, convert_csv, open_recording, source_identity

ROWS = 12_000


def make_rows(n=ROWS, seed=3):
    """Values of three digits, so that changing one digit keeps the file size."""
    rng = np.random.default_rng(seed)
    return rng.integers(400, 900, size=(n, 2)).astype(np.int16)


def write_csv(path, arr=None, header=True):
    arr = make_rows() if arr is None else arr
    with open(path, "w", newline="") as f:
        if header:
            f.write("adc1,adc2\n")
        np.savetxt(f, arr, fmt="%d", delimiter=",", newline="\n")
    return arr


def change_one_digit_keep_size_and_time(path, where="first"):
    """Change one digit in the first or the last data line; size and modification time stay the same."""
    st = os.stat(path)
    with open(path, "rb") as f:
        data = bytearray(f.read())
    i = data.index(b"\n") + 1 if where == "first" else data.rindex(b"\n", 0, len(data) - 1) + 1
    data[i] = ord("4") + (data[i] - ord("4") + 1) % 5          # another digit from 4 to 8
    with open(path, "wb") as f:
        f.write(data)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class OpenerBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.cache = os.path.join(self.d, "cache")
        self.msgs = []

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, *parts):
        p = os.path.join(self.d, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def open(self, p):
        return open_recording(p, self.cache, self.msgs.append)

    def slots(self):
        return sorted(f for f in os.listdir(self.cache) if f.endswith(".i16"))

    def meta(self, slot):
        with open(os.path.join(self.cache, slot[:-4] + ".meta.json")) as f:
            return json.load(f)

    def said(self, text):
        return any(text in m for m in self.msgs)


class WhatIsAFileTests(OpenerBase):
    def test_csv_without_ending_is_read_as_csv(self):
        arr = write_csv(self.path("high_1gr_1"))
        rec = self.open(self.path("high_1gr_1"))
        self.assertEqual(rec.n, ROWS)
        self.assertTrue(np.array_equal(np.asarray(rec.data), arr))

    def test_no_ending_gives_the_same_data_as_csv_ending(self):
        write_csv(self.path("a.csv"))
        shutil.copyfile(self.path("a.csv"), self.path("b"))
        ra = self.open(self.path("a.csv"))
        rb = self.open(self.path("b"))
        self.assertTrue(np.array_equal(np.asarray(ra.data), np.asarray(rb.data)))
        self.assertTrue(np.array_equal(ra.blocks, rb.blocks))

    def test_csv_with_a_misleading_ending_is_still_read_as_csv(self):
        arr = write_csv(self.path("looks_binary.i16"))
        rec = self.open(self.path("looks_binary.i16"))
        self.assertTrue(np.array_equal(np.asarray(rec.data), arr))

    def test_file_without_header_keeps_its_first_row(self):
        arr = write_csv(self.path("nohead"), header=False)
        rec = self.open(self.path("nohead"))
        self.assertEqual(rec.n, ROWS)
        self.assertEqual(rec.data[0].tolist(), arr[0].tolist())
        self.assertTrue(np.array_equal(np.asarray(rec.data), arr))
        self.assertEqual(rec.blocks.shape[0], -(-ROWS // BLOCK))

    def test_unknown_file_gives_a_clear_error_with_the_sniff_detail(self):
        p = self.path("other.csv")
        with open(p, "w") as f:
            f.write("time,value\n1,2\n3,4\n")
        with self.assertRaises(RecordingError) as cm:
            self.open(p)
        text = str(cm.exception)
        self.assertIn("not a recording", text)
        self.assertIn('"time,value"', text)
        self.assertFalse(os.path.exists(self.cache) and os.listdir(self.cache))   # nothing was converted

    def test_binary_noise_is_never_read_as_numbers(self):
        p = self.path("noise")
        with open(p, "wb") as f:
            f.write(bytes(range(256)) * 40)
        with self.assertRaises(RecordingError) as cm:
            self.open(p)
        self.assertIn("not readable text", str(cm.exception))

    def test_numpy_file_is_unknown_even_with_a_sidecar(self):
        p = self.path("x.npy")
        np.save(p, make_rows())
        with open(self.path("x.meta.json"), "w") as f:
            f.write("{}")
        with self.assertRaises(RecordingError) as cm:
            self.open(p)
        self.assertIn("NumPy", str(cm.exception))

    def test_missing_file_is_an_error(self):
        with self.assertRaises(RecordingError) as cm:
            self.open(self.path("nothing"))
        self.assertIn("not a file", str(cm.exception))

    def test_convert_csv_refuses_an_unknown_file_too(self):
        p = self.path("other")
        with open(p, "w") as f:
            f.write("a,b,c\n1,2,3\n")
        with self.assertRaises(RecordingError):
            convert_csv(p, self.cache, self.msgs.append)

    def test_converted_binary_file_opens_as_binary(self):
        arr = write_csv(self.path("rec.csv"))
        rec = self.open(self.path("rec.csv"))
        again = open_recording(rec.path, self.cache, self.msgs.append)
        self.assertEqual(again.n, ROWS)
        self.assertTrue(np.array_equal(np.asarray(again.data), arr))
        self.assertEqual(again.source, os.path.realpath(rec.path))


class CacheMetaTests(OpenerBase):
    def test_meta_has_path_size_time_in_ns_and_hash(self):
        p = self.path("rec.csv")
        write_csv(p)
        rec = self.open(p)
        src = self.meta(self.slots()[0])["source"]
        real, size, fingerprint = source_identity(p)
        st = os.stat(p)
        self.assertEqual(src["real_path"], real)
        self.assertEqual(src["size"], st.st_size)
        self.assertEqual(src["mtime_ns"], st.st_mtime_ns)
        self.assertEqual(src["fingerprint"], fingerprint)
        self.assertEqual(rec.source, real)
        self.assertEqual(rec.source_size, size)
        self.assertEqual(rec.source_fingerprint, fingerprint)

    def test_cache_is_reused_when_everything_matches(self):
        p = self.path("rec.csv")
        write_csv(p)
        self.open(p)
        self.msgs.clear()
        self.open(p)
        self.assertTrue(self.said("cache found"))
        self.assertFalse(self.said("converting"))


class ChangedContentTests(OpenerBase):
    def check_change(self, where, rows):
        p = self.path("rec.csv")
        write_csv(p, make_rows(rows))
        self.open(p)
        before = os.stat(p)
        change_one_digit_keep_size_and_time(p, where)
        after = os.stat(p)
        self.assertEqual((before.st_size, before.st_mtime_ns), (after.st_size, after.st_mtime_ns))
        self.msgs.clear()
        rec = self.open(p)
        self.assertTrue(self.said("content changed"), self.msgs)
        self.assertTrue(self.said("converting"))
        raw = np.loadtxt(p, delimiter=",", skiprows=1, dtype=np.int16)
        self.assertTrue(np.array_equal(np.asarray(rec.data), raw))

    def test_changed_first_part_with_same_size_and_time(self):
        self.check_change("first", ROWS)

    def test_changed_last_part_of_a_big_file_with_same_size_and_time(self):
        self.check_change("last", 300_000)          # about 2.4 MB, so the last 1 MB is a different part than the first

    def test_changed_size_is_converted_again(self):
        p = self.path("rec.csv")
        write_csv(p)
        self.open(p)
        write_csv(p, make_rows(ROWS + 100, seed=4))
        self.msgs.clear()
        rec = self.open(p)
        self.assertEqual(rec.n, ROWS + 100)
        self.assertTrue(self.said("changed since"))

    def test_incomplete_cache_is_rebuilt(self):
        p = self.path("rec.csv")
        write_csv(p)
        self.open(p)
        slot = self.slots()[0]
        meta = self.meta(slot)
        meta["rows"] += 1
        with open(os.path.join(self.cache, slot[:-4] + ".meta.json"), "w") as f:
            json.dump(meta, f)
        self.msgs.clear()
        rec = self.open(p)
        self.assertTrue(self.said("incomplete"))
        self.assertEqual(self.meta(slot)["rows"], rec.n)


class SameNameTests(OpenerBase):
    def test_same_name_other_folder_with_other_content_gets_its_own_cache(self):
        one, two = self.path("one", "rec.csv"), self.path("two", "rec.csv")
        a = write_csv(one, make_rows(seed=3))
        b = write_csv(two, make_rows(seed=5))
        self.open(one)
        first_hash = file_hash(os.path.join(self.cache, "rec.i16"))
        first_meta = file_hash(os.path.join(self.cache, "rec.meta.json"))
        self.msgs.clear()
        rec = self.open(two)
        short = hashlib.sha256(os.path.realpath(two).encode("utf-8")).hexdigest()[:8]
        self.assertEqual(self.slots(), ["rec.i16", f"rec_{short}.i16"])
        self.assertTrue(self.said("already used"))
        self.assertTrue(np.array_equal(np.asarray(rec.data), b))
        # the first cache is exactly as it was
        self.assertEqual(file_hash(os.path.join(self.cache, "rec.i16")), first_hash)
        self.assertEqual(file_hash(os.path.join(self.cache, "rec.meta.json")), first_meta)
        # both are found again, each with its own data
        self.msgs.clear()
        ra, rb = self.open(one), self.open(two)
        self.assertEqual(sum("cache found" in m for m in self.msgs), 2)
        self.assertTrue(np.array_equal(np.asarray(ra.data), a))
        self.assertTrue(np.array_equal(np.asarray(rb.data), b))

    def test_same_name_other_folder_with_same_size_and_other_content(self):
        one, two = self.path("one", "rec.csv"), self.path("two", "rec.csv")
        write_csv(one)
        shutil.copyfile(one, two)
        change_one_digit_keep_size_and_time(two, "first")
        os.utime(two, ns=(os.stat(one).st_atime_ns, os.stat(one).st_mtime_ns))
        self.open(one)
        self.open(two)
        self.assertEqual(len(self.slots()), 2)

    def test_identical_copies_in_two_folders_share_one_cache(self):
        one, two = self.path("one", "rec.csv"), self.path("two", "rec.csv")
        write_csv(one)
        shutil.copyfile(one, two)
        self.open(one)
        self.msgs.clear()
        rec = self.open(two)
        self.assertEqual(self.slots(), ["rec.i16"])
        self.assertTrue(self.said("cache found"))
        self.assertTrue(self.said("new location"))
        self.assertEqual(self.meta("rec.i16")["source"]["real_path"], os.path.realpath(two))
        self.assertEqual(rec.source, os.path.realpath(two))

    def test_link_and_target_share_one_cache_entry(self):
        target = self.path("rec")
        write_csv(target)
        link = self.path("rec.csv")
        os.symlink("rec", link)
        self.open(link)
        self.msgs.clear()
        rec = self.open(target)
        self.assertEqual(self.slots(), ["rec.i16"])
        self.assertTrue(self.said("cache found"))
        self.assertEqual(self.meta("rec.i16")["source"]["real_path"], os.path.realpath(target))
        self.assertEqual(rec.source, os.path.realpath(target))


class OldCacheTests(OpenerBase):
    def make_legacy(self, p):
        """Convert once, then rewrite the meta in the old format (no path, no hash, seconds only)."""
        rec = self.open(p)
        slot = self.slots()[0]
        st = os.stat(p)
        meta = self.meta(slot)
        legacy = {"source": {"size": st.st_size, "mtime": int(st.st_mtime)}, "rows": meta["rows"],
                  "convert_seconds": meta["convert_seconds"]}
        with open(os.path.join(self.cache, slot[:-4] + ".meta.json"), "w") as f:
            json.dump(legacy, f)
        return slot, legacy

    def test_old_cache_that_matches_is_kept_and_upgraded_in_place(self):
        p = self.path("rec.csv")
        write_csv(p)
        slot, legacy = self.make_legacy(p)
        base = os.path.join(self.cache, slot[:-4])
        before = {ext: (file_hash(base + ext), os.stat(base + ext).st_mtime_ns) for ext in (".i16", ".blocks.npy")}
        self.msgs.clear()
        self.open(p)
        self.assertTrue(self.said("cache found"))
        self.assertFalse(self.said("converting"))
        self.assertEqual(self.slots(), [slot])
        for ext, was in before.items():
            self.assertEqual((file_hash(base + ext), os.stat(base + ext).st_mtime_ns), was, ext)
        meta = self.meta(slot)
        self.assertEqual(meta["rows"], legacy["rows"])
        self.assertEqual(meta["convert_seconds"], legacy["convert_seconds"])
        self.assertEqual(meta["source"]["real_path"], os.path.realpath(p))
        self.assertEqual(meta["source"]["fingerprint"], source_identity(p)[2])
        self.assertEqual(meta["source"]["mtime_ns"], os.stat(p).st_mtime_ns)

    def test_old_cache_that_does_not_match_is_not_overwritten(self):
        p = self.path("rec.csv")
        write_csv(p)
        slot, legacy = self.make_legacy(p)
        base = os.path.join(self.cache, slot[:-4])
        kept = {ext: file_hash(base + ext) for ext in (".i16", ".meta.json")}
        write_csv(p, make_rows(ROWS + 50, seed=8))                    # the file is now different
        self.msgs.clear()
        rec = self.open(p)
        self.assertEqual(rec.n, ROWS + 50)
        self.assertEqual(len(self.slots()), 2)
        self.assertTrue(self.said("already used"))
        for ext, h in kept.items():
            self.assertEqual(file_hash(base + ext), h, ext)


if __name__ == "__main__":
    unittest.main()
