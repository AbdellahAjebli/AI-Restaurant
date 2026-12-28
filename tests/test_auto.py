"""python -m unittest discover tests"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from app import vision
from app.autotables import TableFinder, _iou, table_top
from app.seating import GuestCounter, table_of
from app.staff import StaffFilter

TABLE = np.float32([[400, 300], [600, 300], [600, 380], [400, 380]])
FAR_TABLE = np.float32([[900, 100], [1000, 100], [1000, 140], [900, 140]])


class TableTopTest(unittest.TestCase):
    def test_legs_are_removed(self):
        mask = np.zeros((400, 400), bool)
        mask[100:160, 50:350] = True
        mask[160:380, 60:80] = True
        mask[160:380, 320:340] = True
        top = table_top(mask)
        self.assertLess(top[:, 1].max(), 175)

    def test_round_table_stays_round(self):
        mask = np.zeros((400, 400), np.uint8)
        cv2.ellipse(mask, (200, 200), (150, 60), 0, 0, 360, 1, -1)
        outline = table_top(mask > 0)
        self.assertGreater(len(outline), 8)

    def test_tiny_mask_is_ignored(self):
        self.assertIsNone(table_top(np.zeros((50, 50), bool)))


class MergeTest(unittest.TestCase):
    CHAIR = [380, 300, 440, 420]

    def look(self, *tops, decoys=()):
        return [(t, 0.4) for t in tops], [self.CHAIR], [], list(decoys)

    def test_same_table_in_every_frame_is_one_table(self):
        looks = [self.look(TABLE + shift) for shift in (0, 3, -2)]
        self.assertEqual(len(TableFinder()._merge(looks, 1280, 720)), 1)

    def test_table_seen_once_in_five_frames_is_dropped(self):
        looks = [self.look(TABLE)] + [self.look()] * 4
        self.assertEqual(TableFinder()._merge(looks, 1280, 720), [])

    def test_lamp_is_not_a_table(self):
        looks = [self.look(TABLE, decoys=[(TABLE, 0.5)])]
        self.assertEqual(TableFinder()._merge(looks, 1280, 720), [])

    def test_table_without_any_chair_needs_a_good_score(self):
        looks = [self.look(FAR_TABLE)]
        self.assertEqual(TableFinder()._merge(looks, 1280, 720), [])


class SeatingTest(unittest.TestCase):
    def test_person_beside_the_table_is_seated_there(self):
        self.assertEqual(table_of((330, 260, 420, 400), [FAR_TABLE, TABLE]), 1)

    def test_standing_or_distant_people_have_no_table(self):
        self.assertIsNone(table_of((380, 150, 440, 400), [TABLE]))
        self.assertIsNone(table_of((100, 260, 190, 400), [TABLE]))

    def test_person_close_to_the_camera_does_not_take_a_far_table(self):
        self.assertIsNone(table_of((800, 60, 1100, 700), [FAR_TABLE]))

    def test_a_missed_detection_does_not_change_the_count(self):
        counter = GuestCounter()
        counts = [counter.update("T1", c, i * 0.2) for i, c in enumerate([2, 2, 2, 0, 2, 1, 2])]
        self.assertEqual(counts[-1], 2)

    def test_guests_who_left_are_no_longer_counted(self):
        counter = GuestCounter()
        for i in range(30):
            count = counter.update("T1", 2 if i < 10 else 0, i * 0.5)
        self.assertEqual(count, 0)


class SettledTest(unittest.TestCase):
    def stay(self, seconds, look, tables=("T1",)):
        f = StaffFilter()
        for i in range(int(seconds * 5)):
            now = i * 0.2
            f.add_score(1, look, 0.5, now)
            f.sit(1, tables[int(now) % len(tables)], now)
        return f

    def test_someone_who_stays_is_a_client_despite_their_clothes(self):
        self.assertTrue(self.stay(8, 0.7).is_settled(1))

    def test_a_clear_uniform_needs_more_time(self):
        self.assertFalse(self.stay(8, 0.97).is_settled(1))
        self.assertTrue(self.stay(27, 0.97).is_settled(1))

    def test_someone_going_from_table_to_table_is_not_settled(self):
        self.assertFalse(self.stay(12, 0.7, ("T1", "T2", "T3")).is_settled(1))


class ConfigTest(unittest.TestCase):
    def load(self, content):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(content), encoding="utf-8")
            with mock.patch.object(vision, "CONFIG_PATH", path):
                return vision.Vision().cfg

    def test_old_config_switches_to_automatic_mode(self):
        self.assertEqual(self.load({"model_mode": "persons_zones"})["model_mode"], "auto")

    def test_later_choice_of_another_mode_is_kept(self):
        cfg = self.load({"model_mode": "persons_zones", "auto_ready": True})
        self.assertEqual(cfg["model_mode"], "persons_zones")


class IouTest(unittest.TestCase):
    def test_identical_and_disjoint(self):
        self.assertAlmostEqual(_iou(TABLE, TABLE), 1.0, places=3)
        self.assertEqual(_iou(TABLE, FAR_TABLE), 0.0)


if __name__ == "__main__":
    unittest.main()
