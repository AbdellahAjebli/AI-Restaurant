import unittest

from app.seating import HiddenGuests, Stillness, drop_doubles, join_neighbours


class DropDoublesTest(unittest.TestCase):
    def test_bust_and_whole_body_are_one_person(self):
        whole, bust = ([1090, 370, 1226, 578], 5), ([1129, 370, 1226, 498], 9)
        self.assertEqual(drop_doubles([whole, bust]), [whole])
        self.assertEqual(drop_doubles([bust, whole]), [whole])

    def test_person_behind_another_is_kept(self):
        front, behind = ([100, 100, 220, 400], 1), ([120, 40, 210, 200], 2)
        self.assertEqual(len(drop_doubles([front, behind])), 2)

    def test_identical_boxes_do_not_erase_each_other(self):
        self.assertEqual(len(drop_doubles([([0, 0, 10, 20], 1), ([0, 0, 10, 20], 2)])), 2)


class StillnessTest(unittest.TestCase):
    def test_two_people_walking_in_line_are_not_settled(self):
        still = Stillness()
        still.update([[0, 0, 1, 1]], 0.0, [9])
        for step in range(12):
            x = step * 0.3
            result = still.update([[x, 0, x + 1, 2], [x - 1.2, 0, x - 0.2, 2]], 5 + step * 0.4, [1, 2])
        self.assertEqual(result, [False, False])

    def test_seated_person_with_a_new_number_stays_settled(self):
        still = Stillness()
        for step in range(6):
            still.update([[0, 0, 1, 2]], step * 0.5, [1])
        self.assertEqual(still.update([[0, 0, 1, 2]], 3.0, [7]), [True])


class HiddenGuestsTest(unittest.TestCase):
    GUEST = ([10, 10, 20, 30], "T1", 1)
    WAITER = ([8, 0, 22, 32], 2)

    def seated(self):
        hidden = HiddenGuests()
        for now in range(4):
            self.assertEqual(hidden.update([self.GUEST], [], float(now)), [])
        return hidden

    def test_guest_behind_a_waiter_still_counts(self):
        hidden = self.seated()
        self.assertEqual(hidden.update([], [self.WAITER], 4.0), ["T1"])
        self.assertEqual(hidden.update([self.GUEST], [], 5.0), [])

    def test_guest_who_leaves_is_not_kept(self):
        hidden = self.seated()
        self.assertEqual(hidden.update([], [], 4.0), [])
        hidden = self.seated()
        self.assertEqual(hidden.update([], [(self.WAITER[0], 1)], 4.0), [])

    def test_guest_seen_again_beside_the_waiter_is_not_lost(self):
        hidden = self.seated()
        hidden.update([], [self.WAITER], 4.0)
        # Réapparu, mais pas encore considéré comme installé.
        self.assertEqual(hidden.update([], [self.WAITER, ([10, 10, 20, 30], 1)], 4.4), ["T1"])
        self.assertEqual(hidden.update([], [self.WAITER], 4.8), ["T1"])

    def test_patience_has_an_end(self):
        hidden = self.seated()
        for now in range(4, 80):
            found = hidden.update([], [self.WAITER], float(now))
        self.assertEqual(found, [])


class JoinNeighboursTest(unittest.TestCase):
    BOXES = [[0, 100, 100, 300], [90, 105, 190, 300], [180, 100, 280, 295], [600, 100, 700, 300]]

    def test_guests_in_a_row_share_the_only_table(self):
        self.assertEqual(join_neighbours(self.BOXES, [None, None, 0, None], [True] * 4), [0, 0, 0, None])

    def test_standing_people_and_other_tables_are_left_alone(self):
        self.assertEqual(join_neighbours(self.BOXES, [None, None, 0, None], [True, False, True, True]), [None, None, 0, None])
        self.assertEqual(join_neighbours(self.BOXES, [None, None, 0, 1], [True] * 4), [None, None, 0, 1])


if __name__ == "__main__":
    unittest.main()
