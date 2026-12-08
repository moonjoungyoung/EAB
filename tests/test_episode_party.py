from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np

from src.episode_party import EpisodeParty
from src.image_matcher import read_image

ROOT=Path(__file__).resolve().parents[1]
FIXTURES=Path(__file__).parent/'fixtures/episode-party'


class EpisodePartyTests(unittest.TestCase):
    def setUp(self):
        self.party=EpisodeParty(ROOT)

    def screen(self,n):
        return read_image(FIXTURES/f'{n}.png')

    def test_real_korean_condition_ocr(self):
        self.assertEqual(self.party.condition(self.screen(1214)),'fire')

    def test_all_five_element_conditions_and_verified_unrestricted(self):
        common=['지역최초클리어','이어하기없이클리어']
        for korean,element in self.party.ELEMENTS.items():
            self.assertEqual(self.party.parse_conditions(common+[korean+'속성영웅1명파티편성']),element)
        self.assertEqual(self.party.parse_conditions(common+['전투불능영웅없이클리어']),'any')
        self.assertIsNone(self.party.parse_conditions(common+[None]))
        self.assertIsNone(self.party.parse_conditions(common+['화염속성영웅2명파티편성']))
        self.assertIsNone(self.party.parse_conditions(common+['알수없는조건']))

    def test_low_confidence_or_missing_line_never_means_any(self):
        self.party.ocr=Mock(return_value=([['지역최초클리어',.5]],None))
        self.assertIsNone(self.party.condition(self.screen(1214)))
        self.assertEqual(self.party.ocr.call_count,3)

    def test_bottom_slot_color_requires_no_edit_overlay(self):
        self.assertFalse(self.party.bottom_matches(self.screen(1214),'fire'))
        self.assertTrue(self.party.bottom_matches(self.screen(1214),'forest'))
        self.assertTrue(self.party.bottom_matches(self.screen(1224),'fire'))
        for n in (1220,1221,1223):
            for element in self.party.HUES:
                self.assertFalse(self.party.bottom_matches(self.screen(n),element))

    def test_real_fire_roster_stages_after_filter_verification(self):
        self.party._verified_filter='fire'
        self.assertEqual(self.party.roster(self.screen(1220),'fire')[0],'roster')
        self.assertEqual(self.party.roster(self.screen(1221),'fire'),('roster_apply',('fire',954,279)))
        self.assertEqual(self.party.roster(self.screen(1223),'fire'),('roster_place',('fire',437,431)))
        self.assertIsNone(self.party.roster(self.screen(1224),'fire'))

    def test_filter_path_and_selected_ice_candidate(self):
        self.assertEqual(self.party.roster(self.screen(1244),'ice'),('roster_filter',('ice',1057,92)))
        self.assertEqual(self.party.roster(self.screen(1245),'ice'),('roster_filter_choose',('ice',591,197)))
        self.assertEqual(self.party.roster(self.screen(1246),'ice'),('roster_filter_close',('ice',1057,92)))
        self.assertEqual(self.party.roster(self.screen(1247),'ice'),('roster_apply',('ice',954,279)))

    def test_multiple_active_filters_are_trimmed_before_closing(self):
        self.assertEqual(self.party.roster(self.screen(1251),'light'),('roster_filter_trim',('light',591,197)))
        self.assertEqual(self.party.roster(self.screen(1252),'light'),('roster_filter_close',('light',1057,92)))
        self.assertEqual(self.party.roster(self.screen(1253),'light'),('roster_apply',('light',954,279)))

    def test_stage_reset_requires_new_filter_verification(self):
        self.party.roster(self.screen(1246),'ice')
        self.party.reset_stage()
        self.assertEqual(self.party.roster(self.screen(1247),'ice')[0],'roster_filter')

    def test_missing_candidate_never_returns_a_click(self):
        self.party._verified_filter='ice'
        self.assertIsNone(self.party.roster(self.screen(1220),'ice'))
        self.assertIsNone(self.party.roster(np.zeros((720,1280,3),np.uint8),'fire'))


if __name__=='__main__':
    unittest.main()
