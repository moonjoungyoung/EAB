"""Episode screens use bounded icon matches on the normalized game frame."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from .arena_observer import ArenaObserver
from .episode_party import EpisodeParty
from .image_matcher import read_image


class EpisodeObserver(ArenaObserver):
    ACTIONS = {
        'screensaver': (950, 580), 'lobby': (1190, 174),
        'leaf_refill': (747, 550), 'chapter_next': (251, 109), 'prepare': (1120, 662), 'supporter': (400, 234),
        'team_select': (1090, 662), 'team_unmet': (437, 499),
        'team_ready': (1140, 660), 'skip': (1204, 38),
        'skip_confirm': (745, 459), 'clear': (637, 570),
        'star_reward': (640, 558), 'result': (1130, 667), 'reward': (639, 511),
    }

    def __init__(self, resource_root=None):
        base = Path(resource_root) if resource_root else Path(
            getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1]))
        self.arena = ArenaObserver(base)
        self.party = EpisodeParty(base)
        self.root = base / 'images/episode'
        self.layout = json.loads((self.root / 'layout.json').read_text(encoding='utf-8'))
        self.templates = {key: read_image(self.root / value['file'])
                          for key, value in self.layout.items()}
        if any(image is None for image in self.templates.values()):
            raise RuntimeError('에피소드 인식 이미지가 누락되었습니다.')
        self.element = None
        self.story_visible = False
        self.last_verified_slot = None

    def has(self, frame, name, threshold=.88):
        return super().has(frame, name, threshold, margin=9)

    @staticmethod
    def _battle_pause(frame):
        # The two white pause bars remain opaque across changing battle backgrounds.
        crop = frame[9:56, 1218:1264]
        white = ((crop.min(axis=2) > 220) &
                 (np.ptp(crop, axis=2) < 20)).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(white)
        bars = sorted((int(x), int(y)) for x, y, w, h, size in stats[1:count]
                      if 5 <= w <= 11 and 27 <= h <= 36 and size > 145)
        return any(12 <= b[0] - a[0] <= 20 and abs(b[1] - a[1]) < 3
                   for a, b in zip(bars, bars[1:]))

    def _slot_matches(self, frame, element):
        # Retain the verified badge between stages. Match again on the live
        # team screen so manual edits or a party preset change are respected.
        if self.last_verified_slot is not None:
            previous, badge = self.last_verified_slot
            if previous == element:
                region = frame[247:324, 396:454]
                difference = cv2.matchTemplate(region, badge, cv2.TM_SQDIFF)
                if difference.min() / badge.size < 4:
                    return True
        if not self.party.bottom_matches(frame, element):
            return False
        self.last_verified_slot = element, frame[262:309, 406:442].copy()
        return True

    def _team(self, frame):
        if self.element and self.party.filter_open(frame):
            return self.party.roster(frame, self.element)
        if self.has(frame, 'plus'):
            if self.element is None:
                return None
            if self.has(frame, 'swap') or self.has(frame, 'remove'):
                return self.party.roster(frame, self.element)
            if self._slot_matches(frame, self.element):
                return ('team_ready', self.element)
            return None
        if not self.has(frame, 'mission_star'):
            return None
        # The mission panel moves with the game layout. Align all three
        # text crops to the diamond already verified on this frame.
        x, y, w, h = self.layout['mission_star']['rect']
        roi = frame[y-9:y+h+9, x-9:x+w+9]
        scores = cv2.matchTemplate(roi, self.templates['mission_star'], cv2.TM_CCOEFF_NORMED)
        _, _, _, (dx, dy) = cv2.minMaxLoc(scores)
        element = self.party.condition(frame, offset=(dx-9, dy-9))
        if element is None:
            return None
        self.element = element
        ready = element == 'any' or self._slot_matches(frame, element)
        return ('team_ready' if ready else 'team_unmet', element)

    @staticmethod
    def _ring_coverage(mask, cx, cy, radii):
        angles = np.deg2rad(np.arange(0, 360, 5))
        hits = [mask[np.rint(cy + radius * np.sin(angles)).astype(int),
                     np.rint(cx + radius * np.cos(angles)).astype(int)]
                for radius in radii]
        return np.any(hits, axis=0).mean()

    def _chapter_arrow(self, frame):
        # The semi-transparent chevron changes color with the chapter artwork.
        # Match its silhouette against the local header background.
        def silhouette(image):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 11, -13)
        roi = silhouette(frame[89:129, 230:275])
        arrow = silhouette(self.templates['chapter_arrow'])
        return cv2.matchTemplate(roi, arrow, cv2.TM_CCOEFF_NORMED).max() > .76

    def _chapter_complete(self, frame):
        # A completed stage has a green tick on the selected node. During
        # normal progression the newly selected stage has no tick.
        if not self.has(frame, 'stage_checked', threshold=.79):
            return False
        gauge = cv2.cvtColor(frame[622:699, 15:94], cv2.COLOR_BGR2HSV)
        green = cv2.inRange(gauge, (31, 105, 65), (94, 255, 255))
        if self._ring_coverage(green, 38, 38, range(29, 35)) >= .98:
            return True
        # A chapter can finish with missing mission stars. In that case
        # require the selected node to be cleared and the row below it empty.
        crop = frame[292:373, 13:94]
        edges = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 45, 95)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        return self._ring_coverage(edges, 40, 40, range(25, 30)) < .60

    def _story_icon(self, frame, name, threshold=.90):
        x, y, w, h = self.layout[name]['rect']
        roi = cv2.cvtColor(frame[y-9:y+h+9, x-9:x+w+9], cv2.COLOR_BGR2GRAY)
        template = cv2.cvtColor(self.templates[name], cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
        # Silhouette is stable across backgrounds. Dimmed icons beneath a
        # confirmation dialog retain the silhouette but lose their brightness.
        return score >= threshold and np.percentile(roi[dy:dy+h, dx:dx+w], 90) >= 95

    def observe(self, frame):
        if frame is None or frame.shape != (720, 1280, 3):
            raise RuntimeError('에피소드 화면은 1280×720 캡처가 필요합니다.')
        has = lambda marker: self.has(frame, marker)
        if has('refill_leaf') and has('refill_energy') and has('refill_gem'):
            selected = has('refill_selected') and has('refill_buy')
            return ('leaf_refill' if selected else 'refill_unavailable', None)
        if self.story_visible and has('confirm_blue') and has('cancel_brown'):
            return ('skip_confirm', None)
        if ((self._story_icon(frame, 'skip_arrow') and self._story_icon(frame, 'story_log')) or
                (self._story_icon(frame, 'skip_arrow', .78) and self._story_icon(frame, 'story_log', .78)
                 and self._story_icon(frame, 'story_auto', .78))):
            self.story_visible = True
            return ('skip', None)
        if has('clear_left') and has('clear_right'):
            self.story_visible = False
            return ('clear', None)
        if has('star_divider') and has('star_dismiss'):
            return ('star_reward', None)
        if has('reward_left') and has('reward_right'):
            return ('reward', None)
        if has('result_icon') and has('result_edge'):
            return ('result', None)
        if has('stage_list') and has('prepare'):
            self.element = None
            self.party.reset_stage()
            self.story_visible = False
            if self._chapter_complete(frame):
                return ('chapter_next' if self._chapter_arrow(frame) else 'chapter_end', None)
            return ('prepare', None)
        if has('support_roles'):
            return ('team_select' if has('support_border') else 'supporter', None)
        if has('party'):
            return self._team(frame)
        if self._battle_pause(frame):
            self.story_visible = False
            return ('battle', None)
        if self.arena.has(frame, 'sanctuary') and self.arena.has(frame, 'grid') and self.arena.has(frame, 'pass'):
            return ('lobby', None)
        if self.arena.has(frame, 'screensaver_left') and self.arena.has(frame, 'screensaver_right'):
            return ('screensaver', None)
        return None

    def action(self, state, detail):
        if state.startswith('roster'):
            return detail[1:]
        return self.ACTIONS[state]
