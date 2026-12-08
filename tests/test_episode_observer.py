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
                     'skip_confirm', 'clear', 'result', 'reward', 'star_reward', 'prepare'):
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

    def test_completed_chapter_and_partial_chapter(self):
        for number, state in [(1300, 'prepare'), (1301, 'chapter_next'),
                              (1304, 'chapter_next'), (1305, 'prepare')]:
            self.assertEqual(self.observer.observe(self.frame(f'chapter_{number}')), (state, None))
        # A player may clear the last stage without earning every mission star.
        partial_gauge = self.frame('chapter_1300')[622:699, 15:94]
        for number, state in [(1301, 'prepare'), (1304, 'chapter_next')]:
            frame = self.frame(f'chapter_{number}')
            frame[622:699, 15:94] = partial_gauge
            self.assertEqual(self.observer.observe(frame), (state, None))
        frame[89:129, 230:275] = 0
        self.assertEqual(self.observer.observe(frame), ('chapter_end', None))

    def test_volcano_story_and_dimmed_controls(self):
        self.assertEqual(self.observer.observe(self.frame('story_volcano')), ('skip', None))
        self.assertIsNone(self.observer.observe(self.frame('story_volcano_modal')))
        self.assertEqual(self.observer.observe(self.frame('story_palace')), ('skip', None))

    def test_shifted_mission_panel_preserves_matching_fire_hero(self):
        self.assertEqual(self.observer.observe(self.frame('shifted_mission')), ('team_ready', 'fire'))

    def test_leaf_refill_requires_selected_border_and_buy_button(self):
        frame = self.frame('refill')
        self.assertEqual(self.observer.observe(frame), ('leaf_refill', None))
        frame[300:325, 374:422] = 0
        self.assertEqual(self.observer.observe(frame), ('refill_unavailable', None))

    def test_blank_frame_produces_no_action(self):
        self.assertIsNone(self.observer.observe(np.zeros((720, 1280, 3), np.uint8)))
