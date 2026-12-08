from pathlib import Path
import unittest

import numpy as np

from src.episode_observer import EpisodeObserver
from src.image_matcher import read_image


class EpisodeObserverTests(unittest.TestCase):
    def setUp(self):
        self.observer = EpisodeObserver()

    def frame(self, name):
        return read_image(Path(__file__).parent / 'fixtures/episode' / (name + '.png'))

    def test_recorded_stage_and_battle_screens(self):
        for name in ('prepare', 'supporter', 'team_select', 'battle', 'skip',
                     'skip_confirm', 'clear', 'result', 'reward', 'prepare'):
            with self.subTest(name=name):
                self.assertEqual(self.observer.observe(self.frame(name)), (name, None))

    def test_modal_without_preceding_story_is_not_confirmed(self):
        self.assertIsNone(self.observer.observe(self.frame('skip_confirm')))

    def test_keep_fire_hero_across_stages_and_recheck_after_manual_change(self):
        self.assertEqual(self.observer.observe(self.frame('team_1214')), ('team_unmet', 'fire'))
        self.assertEqual(self.observer.observe(self.frame('team_1224')), ('team_ready', 'fire'))
        self.observer.observe(self.frame('prepare'))
        self.assertEqual(self.observer.last_verified_slot[0], 'fire')
        self.assertEqual(self.observer.observe(self.frame('team_1243')), ('team_ready', 'fire'))
        self.assertEqual(self.observer.observe(self.frame('team_1214')), ('team_unmet', 'fire'))

    def test_blank_frame_produces_no_action(self):
        self.assertIsNone(self.observer.observe(np.zeros((720, 1280, 3), np.uint8)))
