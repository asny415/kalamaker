"""Unit tests for _fix_global_line_order in tolrc.py"""
import unittest
import sys
sys.path.insert(0, '/home/wwq/kalaok')
from tolrc import _fix_global_line_order


def L(section: int, line: int):
    """Shorthand to create a line dict."""
    return {"section": section, "line": line, "text": ""}


def R(start: float, end: float, *lines):
    """Shorthand to create a segment record."""
    return {
        "start": start,
        "end": end,
        "lines": list(lines),
    }


def keys(seg_records):
    """Extract all (section, line) keys across segments in order."""
    result = []
    for r in seg_records:
        for l in r["lines"]:
            result.append((l["section"], l["line"]))
    return result


def is_monotonic(seg_records):
    """Check if lines across segments follow non-decreasing (section, line) order."""
    k = keys(seg_records)
    return k == sorted(k)


class TestFixGlobalLineOrder(unittest.TestCase):

    def test_already_ordered(self):
        """Already ordered -> no-op."""
        recs = [
            R(10, 20, L(0, 0), L(0, 1)),
            R(25, 35, L(0, 2), L(0, 3)),
            R(40, 50, L(1, 0), L(1, 1)),
        ]
        result = _fix_global_line_order(recs)
        self.assertEqual(len(result), 3)
        self.assertTrue(is_monotonic(result))

    def test_single_out_of_order_moved_back(self):
        """(0,3) in later segment must move before (2,4) in earlier segment."""
        recs = [
            R(10, 20, L(0, 2), L(2, 4)),
            R(30, 40, L(0, 3)),  # (0,3) should appear before (2,4)
        ]
        result = _fix_global_line_order(recs)
        self.assertTrue(is_monotonic(result))
        # (0,3) must be in the first segment now
        self.assertTrue(
            any(l["section"] == 0 and l["line"] == 3 for l in result[0]["lines"]))

    def test_entire_segment_emptied(self):
        """All lines out of order -> segment removed."""
        recs = [
            R(10, 20, L(2, 0), L(3, 0)),
            R(30, 40, L(0, 0), L(0, 1)),  # all before (2,0)
        ]
        result = _fix_global_line_order(recs)
        self.assertTrue(is_monotonic(result))
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]["lines"]), 4)

    def test_cascading_move(self):
        """Lines move from C->B, then some from B->A."""
        recs = [
            R(10, 20, L(0, 5), L(1, 0)),
            R(25, 35, L(0, 2), L(1, 5), L(2, 0)),
            R(40, 50, L(0, 3)),  # (0,3) < (1,0) in segment A
        ]
        result = _fix_global_line_order(recs)
        self.assertTrue(is_monotonic(result))
        all_keys = keys(result)
        zero_lines = [k for k in all_keys if k[0] == 0]
        self.assertEqual(zero_lines, sorted(zero_lines))

    def test_prev_empty_moves_all(self):
        """Empty prev segment gets all of curr's lines."""
        recs = [
            R(10, 20),  # empty
            R(25, 35, L(0, 0), L(0, 1)),
            R(40, 50, L(1, 0)),
        ]
        result = _fix_global_line_order(recs)
        self.assertTrue(is_monotonic(result))
        # Empty segment at 10 now has the lines from 25;
        # the segment at 25 was emptied and removed.
        starts = [r["start"] for r in result]
        self.assertIn(10, starts)       # now has lines
        self.assertNotIn(25, starts)    # was drained, removed

    def test_single_segment(self):
        """Single segment -> identity."""
        recs = [R(10, 20, L(0, 0), L(0, 1))]
        result = _fix_global_line_order(recs)
        self.assertEqual(len(result), 1)
        self.assertEqual(keys(result), [(0, 0), (0, 1)])

    def test_no_segments(self):
        """Empty input -> empty output."""
        result = _fix_global_line_order([])
        self.assertEqual(result, [])

    def test_interleaved_sections(self):
        """(0,1) after (2,0) -> must move backward."""
        recs = [
            R(10, 20, L(0, 0)),
            R(25, 35, L(2, 0)),
            R(40, 50, L(0, 1)),  # out of order: (0,1) should be before (2,0)
        ]
        result = _fix_global_line_order(recs)
        self.assertTrue(is_monotonic(result))
        all_keys = keys(result)
        self.assertLess(all_keys.index((0, 1)), all_keys.index((2, 0)))

    def test_multiple_empty_middle_segments(self):
        """Empty segments in between don't block correction."""
        recs = [
            R(10, 20, L(2, 0)),
            R(25, 30),  # empty
            R(35, 40),  # empty
            R(45, 55, L(0, 0)),  # should move forward
        ]
        result = _fix_global_line_order(recs)
        self.assertTrue(is_monotonic(result))
        self.assertTrue(
            any(l["section"] == 0 and l["line"] == 0 for l in result[0]["lines"]))

    def test_equal_section_different_line(self):
        """(2,3) < (2,4), same section -> must move."""
        recs = [
            R(10, 20, L(2, 4)),
            R(25, 35, L(2, 3)),
        ]
        result = _fix_global_line_order(recs)
        self.assertTrue(is_monotonic(result))
        self.assertEqual(len(result), 1)
        self.assertEqual(keys(result), [(2, 3), (2, 4)])

    def test_cascading_across_three_segments(self):
        """A:[(2,0)] B:[(0,0)] C:[(1,0)] — after moving (0,0)→A,
        (1,0) in C must also move to A because (1,0) < (2,0)."""
        recs = [
            R(10, 20, L(2, 0)),
            R(25, 35, L(0, 0)),
            R(40, 50, L(1, 0)),
        ]
        result = _fix_global_line_order(recs)
        self.assertTrue(is_monotonic(result))
        self.assertEqual(keys(result), [(0, 0), (1, 0), (2, 0)])

    def test_section_boundary_no_move(self):
        """(1,0) > (0,9) -> should NOT move."""
        recs = [
            R(10, 20, L(0, 9)),
            R(25, 35, L(1, 0)),
        ]
        result = _fix_global_line_order(recs)
        self.assertEqual(len(result), 2)
        self.assertEqual(keys(result), [(0, 9), (1, 0)])

    def test_black_envelope_real_case(self):
        """Real failing case from 黑色信封."""
        recs = [
            R(55.2, 60.4, L(0, 1)),
            R(60.9, 62.1, L(0, 2), L(2, 4), L(2, 5), L(3, 0), L(3, 1), L(3, 2)),
            R(72.5, 77.7, L(0, 3)),
        ]
        result = _fix_global_line_order(recs)
        self.assertTrue(is_monotonic(result))
        # All section 0 lines must appear before any section 2/3 lines
        all_keys = keys(result)
        max_s0_idx = max(i for i, k in enumerate(all_keys) if k[0] == 0)
        min_s2_idx = min(i for i, k in enumerate(all_keys) if k[0] >= 2)
        self.assertLess(max_s0_idx, min_s2_idx)
        # (0,3) must be adjacent to (0,2)
        idx_02 = all_keys.index((0, 2))
        idx_03 = all_keys.index((0, 3))
        self.assertEqual(idx_03, idx_02 + 1)


if __name__ == "__main__":
    unittest.main()
