import math
from fractions import Fraction
import unittest

from scripts.compare_midpoint_outcomes_v1 import compare


class PairedComparisonTests(unittest.TestCase):
    def test_registered_discordance(self):
        ref = {i: i in (0, 12, 13, 14) for i in range(20)}
        new = {i: i == 6 for i in range(20)}
        result = compare(ref, new)
        self.assertEqual(result['gains'], [6])
        self.assertEqual(result['losses'], [0, 12, 13, 14])
        self.assertEqual(result['exact_mcnemar_two_sided_p'], .375)
        self.assertFalse(result['automatic_checkpoint_selection'])
        self.assertFalse(result['progression_gate_replaced'])

    def test_identical_all_false_and_all_true(self):
        for value in (False, True):
            data = {i: value for i in range(20)}
            with self.subTest(value=value):
                result = compare(data, data)
                self.assertEqual(result['exact_mcnemar_two_sided_p'], 1.0)
                self.assertEqual(result['gains'], [])
                self.assertEqual(result['losses'], [])

    def test_incomplete_extra_and_nonboolean_values(self):
        valid = {i: False for i in range(20)}
        for invalid in ({0: False}, {**valid, 20: False},
                        {i: 0 for i in range(20)},
                        {**valid, 0: None}, {**valid, 0: 'False'}):
            for args in ((valid, invalid), (invalid, valid)):
                with self.subTest(invalid=invalid, position=args[0] is invalid):
                    with self.assertRaises(ValueError):
                        compare(*args)

    def test_reject_non_integer_keys_in_both_mappings(self):
        valid = {i: False for i in range(20)}
        for key in (True, 1.0, False, 0.0, '1'):
            replaced = 0 if key in (False, 0.0) else 1
            invalid = {i: False for i in range(20) if i != replaced}
            invalid[key] = False
            for args in ((valid, invalid), (invalid, valid)):
                with self.subTest(key=repr(key), position=args[0] is invalid):
                    with self.assertRaises(ValueError):
                        compare(*args)

    def test_reject_integer_subclass_and_out_of_range_keys(self):
        class CustomInt(int):
            pass

        valid = {i: False for i in range(20)}
        for key in (CustomInt(1), -1, 20):
            invalid = {i: False for i in range(20) if i != 1}
            invalid[key] = False
            for args in ((valid, invalid), (invalid, valid)):
                with self.subTest(key=repr(key), position=args[0] is invalid):
                    with self.assertRaises(ValueError):
                        compare(*args)

    def test_reject_non_mappings(self):
        valid = {i: False for i in range(20)}
        for invalid in (None, list(range(20)), '0' * 20):
            with self.subTest(value=repr(invalid)):
                with self.assertRaises(TypeError):
                    compare(valid, invalid)

    def test_mapping_order_does_not_affect_result(self):
        valid = {i: i % 2 == 0 for i in range(20)}
        reversed_order = dict(reversed(list(valid.items())))
        self.assertEqual(compare(valid, valid), compare(reversed_order, valid))

    def test_all_discordance_counts_and_swapped_direction(self):
        for gains in range(21):
            for losses in range(21 - gains):
                with self.subTest(gains=gains, losses=losses):
                    ref = {i: i < losses for i in range(20)}
                    candidate = {i: losses <= i < losses + gains for i in range(20)}
                    n = gains + losses
                    p = min(Fraction(1), Fraction(
                        2 * sum(math.comb(n, k) for k in range(min(gains, losses) + 1)),
                        2**n)) if n else Fraction(1)
                    forward = compare(ref, candidate)
                    reverse = compare(candidate, ref)
                    self.assertEqual(forward['exact_mcnemar_two_sided_p'], float(p))
                    self.assertEqual(reverse['exact_mcnemar_two_sided_p'], float(p))
                    self.assertEqual(len(forward['gains']), gains)
                    self.assertEqual(len(forward['losses']), losses)
                    self.assertEqual(reverse['gains'], forward['losses'])
                    self.assertEqual(reverse['losses'], forward['gains'])


if __name__ == '__main__':
    unittest.main()
