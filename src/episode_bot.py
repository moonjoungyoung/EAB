"""Bounded episode progression with guarded party edits and battle submission."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2

from .arena_bot import ArenaBot, _Stopped

logger = logging.getLogger(__name__)


class EpisodeBot(ArenaBot):
    """Reuse the cancellable capture/control lifecycle, not arena flow rules."""

    DISMISS_STATES = {'clear', 'result', 'reward', 'star_reward'}
    RETRYABLE_STATES = DISMISS_STATES | {'prepare'}
    RECOVERY_INTERVAL = 2
    MAX_RUNS = 100
    REASONS = {
        **ArenaBot.REASONS,
        'run_limit_reached': '설정한 에피소드 진행 횟수를 완료했습니다.',
        'result_unresponsive': '결과 화면의 확인 버튼을 세 번 눌러도 화면이 전환되지 않았습니다.',
        'prepare_unresponsive': '전투 준비를 세 번 눌러도 같은 화면이 유지됩니다.',
        'dismiss_unresponsive': '완료 또는 보상 창을 세 번 눌렀지만 같은 화면이 유지됩니다.',
        'state_timeout': '에피소드의 다음 화면을 확인하지 못해 중지했습니다.',
        'refill_unavailable': '잎사귀 구매 선택 또는 구매 완료를 확인하지 못해 중지했습니다.',
        'chapter_end': '챕터를 완료했고 다음 챕터 버튼이 보이지 않아 종료했습니다.',
        'chapter_unchanged': '오른쪽 화살표를 눌렀지만 다음 챕터의 전투 준비 화면을 확인하지 못했습니다.',
        'battle_timeout': '전투 완료를 제한 시간 안에 확인하지 못해 중지했습니다.',
        'condition_unknown': '편성 조건 3줄을 정확히 읽지 못했거나 지원하지 않는 조건입니다. 조건 표시를 확인해 주세요.',
        'roster_candidate_missing': '속성 필터를 적용했지만 화면에 조건과 일치하는 영웅 후보가 보이지 않습니다. 목록을 확인해 주세요.',
        'roster_without_condition': '편성할 속성을 확인하지 못한 영웅 목록에서 중지했습니다.',
        'roster_element_mismatch': '조건과 다른 속성의 영웅이 표시되어 선택하지 않았습니다.',
        'party_edit_failed': '영웅 선택 후 편성 조건이 충족됐는지 확인하지 못했습니다.',
        'party_edit_limit': '편성 변경 횟수 한도에 도달해 중지했습니다.',
        'unexpected_state': '예상한 순서와 다른 화면이 표시되어 중지했습니다.',
    }
    NEXT_STATES = {
        'screensaver': {'lobby'},
        'lobby': {'prepare', 'chapter_next', 'chapter_end'},
        'chapter_next': {'prepare'},
        'chapter_end': set(),
        'prepare': {'supporter', 'team_select', 'team_unmet', 'team_ready'},
        'supporter': {'team_select', 'team_unmet', 'team_ready'},
        'team_select': {'team_unmet', 'team_ready'},
        'team_unmet': {'roster_filter', 'roster', 'roster_apply'},
        'roster_filter': {'roster_filter_choose','roster_filter_trim','roster_filter_close'},
        'roster_filter_choose': {'roster_filter_trim','roster_filter_close'},
        'roster_filter_trim': {'roster_filter_trim','roster_filter_close'},
        'roster_filter_close': {'roster','roster_apply'},
        'roster': {'roster_apply'},
        'roster_apply': {'roster_place'},
        'roster_place': {'team_unmet', 'team_ready'},
        'leaf_refill': {'team_ready'},
        'refill_unavailable': set(),
        'team_ready': {'leaf_refill', 'battle', 'skip', 'clear', 'result'},
        'skip': {'skip_confirm', 'battle', 'clear', 'result'},
        'skip_confirm': {'skip', 'battle', 'clear', 'result', 'prepare', 'supporter', 'team_select'},
        'clear': {'result', 'reward', 'prepare'},
        'result': {'reward', 'star_reward', 'prepare'},
        'reward': {'prepare', 'star_reward'},
        'star_reward': {'prepare', 'reward'},
    }

    def __init__(self, adb_controller, debug_mode=False, runtime_dir=None, observer=None,
                 poll_seconds=2, max_runs=100, battle_timeout=600):
        if observer is None:
            from .episode_observer import EpisodeObserver
            observer = EpisodeObserver()
        super().__init__(adb_controller, debug_mode=debug_mode,
                         runtime_dir=runtime_dir, observer=observer)
        self.runtime_dir = Path(runtime_dir) if runtime_dir else Path.cwd() / 'logs' / 'episode'
        self.poll_seconds = float(poll_seconds)
        self.max_runs = int(max_runs)
        self.battle_timeout = float(battle_timeout)
        if not .1 <= self.poll_seconds <= 30:
            raise ValueError('전투 확인 간격은 0.1~30초여야 합니다.')
        if not 1 <= self.max_runs <= 1000:
            raise ValueError('진행 횟수는 1~1000회여야 합니다.')
        if not 10 <= self.battle_timeout <= 3600:
            raise ValueError('전투 제한 시간은 10~3600초여야 합니다.')

    def _observe(self, frame):
        observation = self.observer.observe(frame)
        if observation is None:
            return (None, None)
        if not isinstance(observation, tuple) or len(observation) != 2:
            raise RuntimeError('unsupported_state')
        hash(observation)  # Observations must be immutable for guarded comparison.
        return observation

    def _guarded_tap(self, observation, position=None):
        state, detail = observation
        if state == 'battle' or (state is None and position != (640, 360)):
            return False
        generation = self._generation
        current = self._observe(self._capture())
        if self._generation != generation or current != observation:
            return False
        position = position if position is not None else self.observer.action(state, detail)
        if not position or len(position) != 2:
            raise RuntimeError('missing_action')
        x, y = map(int, position)
        if not (0 <= x < 1280 and 0 <= y < 720):
            raise RuntimeError('invalid_action_position')
        self._checkpoint()
        if self._generation != generation:
            return False
        if self.adb.tap(x, y, delay=0) is False:
            raise RuntimeError('input_failed')
        logger.info('에피소드 입력: %s (%s, %s)', state or '미인식 화면 중앙', x, y)
        return True

    def run(self):
        if self.is_running:
            raise RuntimeError('episode_already_running')
        self.is_running = True
        self.stats['start_time'] = time.time()
        try:
            result = self._run()
        except _Stopped:
            result = self._result('stopped', 'user_stopped')
        except Exception as exc:
            logger.exception('에피소드 실행 실패')
            result = self._result('failed', str(exc))
        finally:
            self.is_running = False
            self.is_paused = False
            self.stats['end_time'] = time.time()
        if result['status'] == 'failed':
            self._save_diagnostics(result)
        return result

    def _run(self):
        deadline = self._now() + self.STATE_TIMEOUT
        battle_deadline = None
        last_observation = None
        stable_count = 0
        generation = self._generation
        last_action = None
        expected_element = None
        selected_element = None
        edits = 0
        battle_pending = False
        result_seen = False
        refill_submitted = False
        dismiss_attempts = 0
        dismiss_retry_at = 0

        next_center_tap = self._now() + self.RECOVERY_INTERVAL
        while True:
            observation = self._observe(self._capture())
            state, detail = observation
            if generation != self._generation:
                generation = self._generation
                stable_count = 0
            stable_count = stable_count + 1 if observation == last_observation else 1
            last_observation = observation
            if battle_deadline is not None and self._now() >= battle_deadline:
                return self._result('failed', 'battle_timeout')
            if battle_deadline is None and self._now() >= deadline:
                reason = ('party_edit_failed' if last_action is not None and
                          last_action[0] == 'roster_place' else 'state_timeout')
                if last_action and last_action[0] == 'chapter_next':
                    reason = 'chapter_unchanged'
                party_error=getattr(getattr(self.observer,'party',None),'last_error',None)
                if state is None and party_error in {'condition_unknown','roster_candidate_missing'}:
                    reason=party_error
                return self._result('failed', reason)
            if state is None:
                if stable_count >= 2 and self._now() >= next_center_tap:
                    self._guarded_tap(observation, (640, 360))
                    next_center_tap = self._now() + self.RECOVERY_INTERVAL
                self._sleep(self.POLL_INTERVAL)
                continue
            next_center_tap = self._now() + self.RECOVERY_INTERVAL
            if stable_count < 2:
                self._sleep(self.poll_seconds if battle_pending else self.POLL_INTERVAL)
                continue
            if state not in self.NEXT_STATES and state != 'battle':
                return self._result('failed', 'unsupported_state')
            self._phase = state
            self.stats['phase'] = state

            if state in {'prepare', 'chapter_next', 'chapter_end'} and result_seen:
                self.stats['completed_runs'] += 1
                logger.info('에피소드 완료: %s회', self.stats['completed_runs'])
                if self.stats['completed_runs'] >= self.max_runs:
                    return self._result('completed', 'run_limit_reached')
                result_seen = False
                refill_submitted = False
                dismiss_attempts = 0
                battle_pending = False
                battle_deadline = None
                expected_element = selected_element = None
                last_action = None
                edits = 0
                stable_count = 0
                deadline = self._now() + self.STATE_TIMEOUT
                self._sleep(1)
                continue

            if state == 'refill_unavailable':
                return self._result('failed', state)
            if state == 'chapter_end':
                return self._result('completed', 'chapter_end')

            if state == 'battle':
                if battle_deadline is None:
                    battle_deadline = self._now() + self.battle_timeout
                battle_pending = True
                last_action = None
                self._sleep(self.poll_seconds)
                continue
            # A submitted battle is never restarted, including after a pause.
            if battle_pending and state not in {'leaf_refill', 'skip', 'skip_confirm', 'clear', 'result', 'reward', 'star_reward'}:
                self._sleep(self.poll_seconds)
                continue
            if last_action is not None:
                action_state, action_detail = last_action
                if state == action_state and state in self.RETRYABLE_STATES:
                    if self._now() < dismiss_retry_at:
                        self._sleep(self.POLL_INTERVAL)
                        continue
                    if dismiss_attempts >= 3:
                        reason = 'result_unresponsive' if state == 'result' else 'dismiss_unresponsive'
                        if state == 'prepare':
                            reason = 'prepare_unresponsive'
                        return self._result('failed', reason)
                elif state == action_state and not (state=='roster_filter_trim' and detail!=action_detail):
                    self._sleep(self.POLL_INTERVAL)
                    continue
                elif state not in self.NEXT_STATES[action_state]:
                    self._sleep(self.POLL_INTERVAL)
                    continue

            if state == 'leaf_refill' and refill_submitted:
                return self._result('failed', 'refill_unavailable')
            if state == 'team_unmet':
                if not isinstance(detail, str) or not detail:
                    return self._result('failed', 'condition_unknown')
                if selected_element == detail:
                    # The team card may be visible before its condition badge
                    # has been refreshed. Wait without making another edit.
                    self._sleep(self.POLL_INTERVAL)
                    continue
                if edits >= 4:
                    return self._result('failed', 'party_edit_limit')
                expected_element = detail
            elif state in {'roster', 'roster_apply', 'roster_place','roster_filter',
                           'roster_filter_choose','roster_filter_trim','roster_filter_close'}:
                if expected_element is None:
                    return self._result('failed', 'roster_without_condition')
                if not isinstance(detail, tuple) or len(detail) != 3 or detail[0] != expected_element:
                    return self._result('failed', 'roster_element_mismatch')
            elif state == 'team_ready':
                expected_element = None

            if self._guarded_tap(observation):
                if last_action != observation:
                    dismiss_attempts = 0
                last_action = observation
                if state in self.RETRYABLE_STATES:
                    dismiss_attempts += 1
                    dismiss_retry_at = self._now() + 3
                deadline = self._now() + self.STATE_TIMEOUT
                stable_count = 0
                if state == 'roster_place':
                    selected_element = expected_element
                    expected_element = None
                    edits += 1
                elif state == 'leaf_refill':
                    refill_submitted = True
                    battle_pending = False
                    battle_deadline = None
                elif state == 'team_ready':
                    battle_pending = True
                    battle_deadline = self._now() + self.battle_timeout
                elif state in {'clear', 'result', 'reward', 'star_reward'}:
                    result_seen = True
                    battle_pending = False
                    battle_deadline = None
            else:
                stable_count = 0
            self._sleep(self.POLL_INTERVAL)

    def _save_diagnostics(self, result):
        try:
            self.runtime_dir.mkdir(parents=True, exist_ok=True)
            (self.runtime_dir / 'episode_failure.json').write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
            if self.last_screen is not None:
                ok, encoded = cv2.imencode('.png', self.last_screen)
                if ok:
                    (self.runtime_dir / 'episode_failure.png').write_bytes(encoded.tobytes())
        except Exception:
            logger.exception('에피소드 진단 저장 실패')
