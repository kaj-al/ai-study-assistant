import unittest

from assistant import SAMPLES, TASKS, build_messages


class MessageTests(unittest.TestCase):
    def test_every_task_and_sample(self):
        for task in TASKS:
            for text in SAMPLES.values():
                self.assertEqual(build_messages(task, text)[1]["content"], text)

    def test_invalid_input(self):
        for task, text in [("Summary", "  "), ("Summary", None), ("Summary", "a" * 3001), ("Other", "hi")]:
            with self.assertRaises(ValueError):
                build_messages(task, text)


if __name__ == "__main__":
    unittest.main()
