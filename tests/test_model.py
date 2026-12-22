import unittest
from svm_classifier import LinearSVM


class LinearSVMTests(unittest.TestCase):
    def setUp(self):
        self.X = [[-3, -2], [-2, -1], [-1, -2], [2, 2], [3, 1], [2, 3]]
        self.y = ["left", "left", "left", "right", "right", "right"]

    def test_learns_linearly_separable_data(self):
        model = LinearSVM(epochs=300, learning_rate=0.03).fit(self.X, self.y)
        self.assertEqual(model.score(self.X, self.y), 1.0)

    def test_multiclass_one_vs_rest(self):
        X = [[2, 0], [2, 1], [-2, 0], [-2, -1], [0, 2], [0, 3]]
        y = ["east", "east", "west", "west", "north", "north"]
        model = LinearSVM(epochs=500).fit(X, y)
        self.assertEqual(model.classes_, ("east", "north", "west"))
        self.assertGreaterEqual(model.score(X, y), 0.83)

    def test_decision_function_is_available(self):
        model = LinearSVM(epochs=50).fit(self.X, self.y)
        scores = model.decision_function([[0, 0]])
        self.assertEqual(set(scores[0]), {"left", "right"})

    def test_rejects_invalid_data(self):
        with self.assertRaises(ValueError):
            LinearSVM().fit([], [])
        with self.assertRaises(ValueError):
            LinearSVM().fit([[1], [1, 2]], ["a", "b"])
        with self.assertRaises(ValueError):
            LinearSVM().fit([[1], [2]], ["a", "a"])

    def test_loss_history_is_recorded(self):
        model = LinearSVM(epochs=20).fit(self.X, self.y)
        self.assertGreater(len(model.loss_history_), 1)
        self.assertTrue(all(value >= 0 for value in model.loss_history_))


if __name__ == "__main__":
    unittest.main()
