"""python -m unittest discover tests"""

import unittest

import numpy as np

from app.staff import StaffFilter, only_staff_at, person_crop
from app.table_tracker import TableRegistry

TABLE = (0.4, 0.4, 0.6, 0.6)
AT_TABLE = (0.35, 0.3, 0.45, 0.6)
FAR = (0.0, 0.0, 0.1, 0.2)


class StaffFilterTest(unittest.TestCase):
    def test_one_bad_score_does_not_make_a_waiter(self):
        f = StaffFilter()
        for i, p in enumerate([0.1, 0.95, 0.1, 0.1]):
            f.add_score(1, p, 0.6, i)
        self.assertFalse(f.is_staff(1))

    def test_repeated_scores_make_a_waiter(self):
        f = StaffFilter()
        f.add_score(1, 0.9, 0.6, 0)
        self.assertFalse(f.is_staff(1))
        self.assertTrue(f.is_pending(1))
        f.add_score(1, 0.9, 0.6, 1)
        f.add_score(1, 0.9, 0.6, 2)
        self.assertTrue(f.is_staff(1))
        self.assertFalse(f.is_pending(1))

    def test_stopping_at_three_tables_makes_a_waiter(self):
        f = StaffFilter()
        for start, table in ((0, "T1"), (10, "T2"), (20, "T3")):
            self.assertFalse(f.is_staff(1))
            for t in range(3):
                f.at_table(1, table, start + t)
        self.assertTrue(f.is_staff(1))

    def test_walking_past_tables_or_staying_at_one_is_a_client(self):
        f = StaffFilter()
        for i, table in enumerate(["T1", "T2", "T3", "T4"]):
            f.at_table(1, table, i)
        for t in range(100):
            f.at_table(2, "T1", t)
        self.assertFalse(f.is_staff(1))
        self.assertFalse(f.is_staff(2))

    def test_unknown_person_is_a_client(self):
        self.assertFalse(StaffFilter().is_staff(None))

    def test_old_tracks_are_forgotten(self):
        f = StaffFilter()
        f.at_table(1, "T1", 0)
        f.forget_old(31)
        self.assertEqual(f.tracks, {})


class TableWithStaffTest(unittest.TestCase):
    def test_only_staff_at_table(self):
        self.assertTrue(only_staff_at(TABLE, [(AT_TABLE, True), (FAR, False)]))
        self.assertFalse(only_staff_at(TABLE, [(AT_TABLE, True), (AT_TABLE, False)]))
        self.assertFalse(only_staff_at(TABLE, [(FAR, True)]))

    def test_table_keeps_its_state_when_a_waiter_comes(self):
        reg = TableRegistry()
        self.assertEqual(reg.state_with_staff(TABLE, 0), "free")
        for t in range(4):
            reg.update([(TABLE, "dirty", 0.9)], t)
        self.assertEqual(reg.state_with_staff(TABLE, 4), "dirty")

    def test_occupied_table_is_released_if_only_a_waiter_remains(self):
        reg = TableRegistry()
        reg.update([(TABLE, "dirty", 0.9)], 0)
        for t in range(1, 11):
            reg.update([(TABLE, "occupied", 0.9)], t)
        states = []
        for i in range(12):
            now = 11 + i * 0.5
            states.append(reg.state_with_staff(TABLE, now))
            reg.update([(TABLE, states[-1], 0.9)], now)
        self.assertEqual(states[:10], ["occupied"] * 10)
        self.assertEqual(states[10:], ["dirty"] * 2)

    def test_short_waiter_visits_do_not_add_up(self):
        reg = TableRegistry()
        for t in range(10):
            reg.update([(TABLE, "occupied", 0.9)], t)
        for t in (10, 20, 30):
            self.assertEqual(reg.state_with_staff(TABLE, t), "occupied")


class PersonCropTest(unittest.TestCase):
    def test_crop_is_square_even_at_the_edge(self):
        crop = person_crop(np.zeros((100, 200, 3), np.uint8), (-5, 40, 30, 120))
        self.assertEqual(crop.shape[0], crop.shape[1])


class TurnedBackTest(unittest.TestCase):
    def test_waiter_seen_from_behind_stays_a_waiter(self):
        staff = StaffFilter()
        for i in range(12):
            staff.add_score(1, 0.98, 0.8, i * 0.4)
        for i in range(12, 17):
            staff.add_score(1, 0.05, 0.8, i * 0.4)
        self.assertTrue(staff.is_staff(1))


if __name__ == "__main__":
    unittest.main()
