"""python -m unittest discover tests"""

import unittest

from app.table_tracker import TableRegistry

LEFT = (0.10, 0.10, 0.30, 0.30)
RIGHT = (0.60, 0.10, 0.80, 0.30)
ZONE = {"id": "T1", "name": "Terrasse", "polygon": [[0.05, 0.05], [0.4, 0.05], [0.4, 0.4], [0.05, 0.4]]}


def feed(registry, frames, start=0.0):
    for i, detections in enumerate(frames):
        registry.update([(box, state, 0.9) for box, state in detections], start + i)
    return start + len(frames) - 1


class TableRegistryTest(unittest.TestCase):
    def test_hidden_table_keeps_its_id_and_state(self):
        reg = TableRegistry()
        now = feed(reg, [[(LEFT, "occupied")]] * 5 + [[]] * 6)
        self.assertEqual([(s.id, s.state) for s in reg.confirmed(now, 20)], [("AUTO-1", "occupied")])
        now = feed(reg, [[(LEFT, "occupied")]], start=now + 1)
        self.assertEqual([s.id for s in reg.confirmed(now, 20)], ["AUTO-1"])

    def test_table_hidden_too_long_is_no_longer_reported(self):
        reg = TableRegistry()
        now = feed(reg, [[(LEFT, "free")]] * 4 + [[]] * 30)
        self.assertEqual(reg.confirmed(now, 20), [])

    def test_detection_in_a_drawn_zone_takes_its_name(self):
        reg = TableRegistry()
        reg.set_zones([ZONE])
        now = feed(reg, [[(LEFT, "free"), (RIGHT, "dirty")]] * 3)
        self.assertEqual({s.id: s.name for s in reg.confirmed(now, 20)}, {"T1": "Terrasse", "AUTO-1": "Table auto 1"})

    def test_brief_false_detection_is_ignored(self):
        reg = TableRegistry()
        now = feed(reg, [[(LEFT, "free")], [(LEFT, "free"), (RIGHT, "free")], [(LEFT, "free")]])
        self.assertEqual([s.id for s in reg.confirmed(now, 20)], ["AUTO-1"])

    def test_single_frame_state_flicker_is_smoothed(self):
        reg = TableRegistry()
        now = feed(reg, [[(LEFT, "occupied")]] * 5 + [[(LEFT, "dirty")]])
        self.assertEqual(reg.confirmed(now, 20)[0].state, "occupied")

    def test_changing_zones_resets_tables(self):
        reg = TableRegistry()
        now = feed(reg, [[(LEFT, "free")]] * 3)
        self.assertTrue(reg.set_zones([ZONE]))
        self.assertFalse(reg.set_zones([ZONE]))
        self.assertEqual(reg.confirmed(now, 20), [])


if __name__ == "__main__":
    unittest.main()
