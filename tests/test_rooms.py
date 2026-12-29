"""Tables suivies quand la caméra bouge, changements de plan, passants."""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from app.camera import CameraMotion, Flow, register, shift, small_gray
from app.rooms import Rooms
from app.scout import choose_looks, find_shots, make_plan
from app.seating import Stillness, table_of
from app.vision import Vision

W, H = 960, 540


def scene(seed):
    """Décor imaginaire plus large que l'image, avec assez de détails pour être suivi."""
    rng = np.random.default_rng(seed)
    image = np.full((H * 2, W * 2, 3), int(rng.integers(40, 200)), np.uint8)
    for _ in range(260):
        x, y = int(rng.integers(0, W * 2)), int(rng.integers(0, H * 2))
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        cv2.rectangle(image, (x, y), (x + int(rng.integers(15, 120)), y + int(rng.integers(15, 90))), color, -1)
    return image


def view(image, x, y=200):
    return image[y : y + H, x : x + W].copy()


TABLE = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.5], [0.4, 0.5]]


def guess(polygon, score=0.7):
    return {"polygon": polygon, "seats": 4, "score": score}


class CameraTest(unittest.TestCase):
    def test_still_camera_does_not_shake(self):
        camera, room = CameraMotion(), scene(1)
        noise = np.random.default_rng(0)
        for _ in range(10):
            frame = np.clip(view(room, 300) + noise.normal(0, 4, (H, W, 3)), 0, 255).astype(np.uint8)
            self.assertFalse(camera.update(small_gray(frame)))
        self.assertFalse(camera.moved)
        self.assertEqual(shift(camera.matrix, (270, 480)), 0.0)

    def test_cut_is_seen_but_not_a_pan(self):
        camera = CameraMotion()
        a, b = scene(1), scene(2)
        cuts = [camera.update(small_gray(view(a, 200 + 8 * i))) for i in range(20)]
        self.assertFalse(any(cuts))
        self.assertTrue(camera.moved)
        self.assertTrue(camera.update(small_gray(view(b, 200))))

    def test_register_refuses_another_room(self):
        self.assertIsNone(register(small_gray(view(scene(1), 200)), small_gray(view(scene(2), 200))))

    def test_flow_and_its_reverse_cancel(self):
        flow = Flow(np.empty((0, 2)), np.empty((0, 2)), np.array([[1, 0, 20], [0, 1, 5], [0, 0, 1.0]]))
        there = flow.move(TABLE, (270, 480))
        np.testing.assert_allclose(flow.reverse().move(there, (270, 480)), TABLE, atol=1e-6)


class RoomsTest(unittest.TestCase):
    def test_table_follows_the_camera(self):
        rooms, room = Rooms(), scene(3)
        rooms.follow(view(room, 300))
        rooms.fill([guess(TABLE)], 1)
        for i in range(1, 21):
            rooms.follow(view(room, 300 + 6 * i))
        (_, polygon), = rooms.visible()
        # Le décor a glissé de 120 pixels vers la gauche.
        self.assertAlmostEqual(float(np.mean(polygon, 0)[0]), 0.5 - 120 / W, delta=0.01)

    def test_late_look_lands_at_the_right_place(self):
        rooms, room = Rooms(), scene(3)
        rooms.follow(view(room, 300))
        look = rooms.begin_look()
        for i in range(1, 21):
            rooms.follow(view(room, 300 + 6 * i))
        rooms.learn(look, [guess(TABLE)])
        (_, polygon), = rooms.visible()
        self.assertAlmostEqual(float(np.mean(polygon, 0)[0]), 0.5 - 120 / W, delta=0.01)

    def test_look_from_the_previous_shot_is_dropped(self):
        rooms = Rooms()
        rooms.follow(view(scene(3), 300))
        look = rooms.begin_look()
        self.assertTrue(rooms.follow(view(scene(4), 300)))
        rooms.learn(look, [guess(TABLE)])
        self.assertEqual(rooms.visible(), [])

    def test_known_shot_gets_its_tables_back(self):
        rooms, a, b = Rooms(), scene(3), scene(4)
        rooms.follow(view(a, 300))
        rooms.fill([guess(TABLE)], 5)
        rooms.follow(view(b, 300))
        self.assertEqual(rooms.visible(), [])
        rooms.follow(view(a, 300))
        self.assertEqual([t.id for t, _ in rooms.visible()], ["T1"])


class FakeFinder:
    """Trouve toujours une table au même endroit du premier décor."""

    def __init__(self, table_at):
        self.table_at = table_at

    @staticmethod
    def fit(frame):
        return frame

    def look(self, frame, device):
        return self.table_at(frame)

    def combine(self, looks, w, h):
        return [guess(p) for p in looks[-1:] if p]


class PlanTest(unittest.TestCase):
    def make(self, frames, table_at):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "film.avi"
            out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (W, H))
            for frame in frames:
                out.write(frame)
            out.release()
            return make_plan(path, FakeFinder(table_at), "cpu")

    def test_each_shot_has_its_own_tables(self):
        a, b = view(scene(5), 200), view(scene(6), 200)
        level = (a.mean() + b.mean()) / 2
        plan = self.make([a] * 30 + [b] * 30, lambda f: TABLE if (f.mean() > level) == (a.mean() > level) else None)
        self.assertEqual([(s.start, s.end) for s in plan.shots], [(0, 29), (30, 59)])
        self.assertEqual(len(plan.tables[29]), 1)
        self.assertEqual(len(plan.tables[30]), 0)

    def test_correction_by_hand_stays_in_its_shot(self):
        a, b = view(scene(5), 200), view(scene(6), 200)
        plan = self.make([a] * 30 + [b] * 30, lambda f: TABLE)
        plan.correct(5, Rooms.edited([]))
        self.assertEqual(len(plan.tables[0]), 0)
        self.assertEqual(len(plan.tables[29]), 0)
        self.assertEqual(len(plan.tables[30]), 1)

    def test_every_shot_is_looked_at_even_on_a_slow_computer(self):
        a, b = view(scene(5), 200), view(scene(6), 200)
        plan = self.make([a] * 30 + [b] * 30, lambda f: None)
        chosen = choose_looks(find_shots(plan.steps), 25, 2)
        self.assertEqual(sorted(chosen.values()), [0, 1])


class PeopleTest(unittest.TestCase):
    def test_passer_by_is_not_a_guest(self):
        still = Stillness()
        still.update([], 0.0)
        seen = [still.update([(0.02 * i, 0.4, 0.02 * i + 0.05, 0.8)], 2 + 0.2 * i)[0] for i in range(15)]
        self.assertFalse(any(seen))

    def test_guest_who_sits_down_is_counted_after_a_moment(self):
        still = Stillness()
        still.update([], 0.0)
        seen = [still.update([(0.4, 0.4, 0.5, 0.8)], 2 + 0.2 * i)[0] for i in range(10)]
        self.assertFalse(seen[0])
        self.assertTrue(seen[-1])

    def test_guest_already_there_counts_from_the_start(self):
        self.assertEqual(Stillness().update([(0.4, 0.4, 0.5, 0.8)], 0.0), [True])

    def test_empty_first_analysis_does_not_delay_guests(self):
        still = Stillness()
        still.update([], 0.0)
        self.assertEqual(still.update([(0.4, 0.4, 0.5, 0.8)], 0.9), [True])

    def test_waiter_leaning_over_a_guest_is_seen_as_standing(self):
        waiter, guest = ((900, 0, 1270, 710), 1), ((600, 260, 1100, 660), 2)
        self.assertTrue(Vision._stands_over(0, [waiter, guest], [0, 0]))
        self.assertFalse(Vision._stands_over(1, [waiter, guest], [0, 0]))
        self.assertFalse(Vision._stands_over(0, [waiter, guest], [0, 1]))

    def test_guest_belongs_to_the_table_in_front(self):
        behind = np.float32([[300, 200], [420, 200], [420, 240], [300, 240]])
        front = np.float32([[260, 380], [560, 380], [560, 480], [260, 480]])
        self.assertEqual(table_of((330, 190, 450, 400), [behind, front]), 1)


if __name__ == "__main__":
    unittest.main()
