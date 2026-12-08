import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.episode_bot import EpisodeBot


class Observer:
    def __init__(self, observations):
        self.observations = observations

    def observe(self, frame):
        return self.observations[int(frame[0,0,0])]

    def action(self, state, detail):
        if state.startswith('roster'):
            return detail[1:]
        return (list(STATES).index(state)+1, 100)


STATES = ['screensaver','lobby','prepare','supporter','team_select','team_unmet','roster','roster_apply','roster_place',
          'roster_filter','roster_filter_choose','roster_filter_trim','roster_filter_close',
          'team_ready','skip','skip_confirm','clear','result','reward','star_reward','battle','chapter_next','chapter_end','leaf_refill','refill_unavailable']


class Controller:
    def __init__(self, sequence):
        self.frames = []
        for index in range(len(sequence)):
            frame=np.zeros((720,1280,3),np.uint8)
            frame[0,0,0]=index
            self.frames.append(frame)
        self.index=0
        self.taps=[]
        self.on_capture=None

    def capture_frame(self):
        frame=self.frames[min(self.index,len(self.frames)-1)]
        self.index+=1
        if self.on_capture:
            self.on_capture()
        return frame

    def tap(self,x,y,delay=0):
        self.taps.append((x,y))
        return True


class EpisodeBotTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.now=0
        self.on_sleep=None
        for name,value in [('time.monotonic',lambda:self.now),('time.sleep',self.sleep)]:
            mock=patch('src.arena_bot.'+name,value)
            mock.start()
            self.addCleanup(mock.stop)

    def sleep(self,seconds):
        self.now+=max(seconds,.001)
        if self.now>2000:
            raise RuntimeError('test clock exceeded')
        if self.on_sleep:
            self.on_sleep()

    def bot(self,sequence,**kwargs):
        observations=[(value,None) if isinstance(value,str) else value for value in sequence]
        controller=Controller(observations)
        bot=EpisodeBot(controller,observer=Observer(observations),runtime_dir=self.temp.name,
                       max_runs=kwargs.pop('max_runs',1),**kwargs)
        return bot,controller

    @staticmethod
    def stable(*states):
        return [state for state in states for _ in range(3)]

    def test_full_flow_edits_only_matching_element_then_counts_after_prepare(self):
        bot,device=self.bot(self.stable('lobby','prepare','supporter','team_select',
            ('team_unmet','fire'),('roster',('fire',1050,220)),
            ('roster_apply',('fire',970,220)),('roster_place',('fire',437,431)),'team_ready',
            'battle','clear','result','reward','prepare'))
        result=bot.run()
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['completed_runs'],1)
        self.assertIn((1050,220),device.taps)
        self.assertEqual(device.taps.count((STATES.index('team_ready')+1,100)),1)

    def test_selected_supporter_skips_supporter_toggle(self):
        bot,device=self.bot(self.stable('prepare','team_select','team_ready',
                                       'battle','clear','result','prepare'))
        self.assertEqual(bot.run()['status'],'completed')
        self.assertNotIn((STATES.index('supporter')+1,100),device.taps)

    def test_skip_and_confirm_work_between_start_and_battle(self):
        bot,device=self.bot(self.stable('team_ready','skip','skip_confirm','battle',
                                       'clear','result','prepare'))
        self.assertEqual(bot.run()['status'],'completed')
        self.assertEqual(device.taps.count((STATES.index('skip')+1,100)),1)
        self.assertEqual(device.taps.count((STATES.index('skip_confirm')+1,100)),1)

    def test_chapter_transition_counts_stage_and_continues(self):
        sequence = self.stable('team_ready', 'battle', 'clear', 'result', 'reward')
        sequence += ['chapter_next'] * 10
        sequence += self.stable('prepare', 'team_select', 'team_ready', 'battle', 'result', 'prepare')
        bot, device = self.bot(sequence, max_runs=2)
        self.assertEqual(bot.run()['completed_runs'], 2)
        self.assertEqual(device.taps.count((STATES.index('chapter_next') + 1, 100)), 1)

    def test_completed_chapter_respects_run_limit_and_missing_arrow(self):
        bot, device = self.bot(self.stable('battle', 'result', 'chapter_next'))
        self.assertEqual(bot.run()['reason_code'], 'run_limit_reached')
        self.assertNotIn((STATES.index('chapter_next') + 1, 100), device.taps)
        bot, device = self.bot(self.stable('chapter_end'))
        self.assertEqual(bot.run()['reason_code'], 'chapter_end')
        self.assertFalse(device.taps)

    def test_unresponsive_chapter_arrow_is_only_clicked_once(self):
        bot, device = self.bot(self.stable('chapter_next'))
        self.assertEqual(bot.run()['reason_code'], 'chapter_unchanged')
        self.assertEqual(len(device.taps), 1)

    def test_result_retries_then_dismisses_both_reward_windows(self):
        bot, device = self.bot(['result'] * 23 + self.stable('reward', 'star_reward', 'prepare'))
        self.assertEqual(bot.run()['completed_runs'], 1)
        self.assertEqual(device.taps.count((STATES.index('result') + 1, 100)), 2)

    def test_each_lingering_completion_screen_has_its_own_retry_budget(self):
        sequence = [state for state in ('clear', 'result', 'reward', 'star_reward')
                    for _ in range(23)]
        bot, device = self.bot(sequence + self.stable('prepare'))
        self.assertEqual(bot.run()['completed_runs'], 1)
        for state in ('clear', 'result', 'reward', 'star_reward'):
            self.assertEqual(device.taps.count((STATES.index(state) + 1, 100)), 2)

    def test_reward_retries_are_bounded(self):
        bot, device = self.bot(self.stable('reward'))
        self.assertEqual(bot.run()['reason_code'], 'dismiss_unresponsive')
        self.assertEqual(len(device.taps), 3)

    def test_result_retries_are_bounded(self):
        bot, device = self.bot(self.stable('result'))
        self.assertEqual(bot.run()['reason_code'], 'result_unresponsive')
        self.assertEqual(len(device.taps), 3)

    def test_refill_rechecks_team_and_submits_only_once(self):
        bot, device = self.bot(self.stable('team_ready', 'leaf_refill', 'team_ready',
                                           'battle', 'result', 'prepare'))
        self.assertEqual(bot.run()['completed_runs'], 1)
        self.assertEqual(device.taps.count((STATES.index('leaf_refill') + 1, 100)), 1)
        self.assertEqual(device.taps.count((STATES.index('team_ready') + 1, 100)), 2)
        bot, device = self.bot(self.stable('team_ready', 'leaf_refill', 'team_ready', 'leaf_refill'))
        self.assertEqual(bot.run()['reason_code'], 'refill_unavailable')
        self.assertEqual(device.taps.count((STATES.index('leaf_refill') + 1, 100)), 1)

    def test_other_payment_selection_stops_without_purchase(self):
        bot, device = self.bot(self.stable('refill_unavailable'))
        self.assertEqual(bot.run()['reason_code'], 'refill_unavailable')
        self.assertEqual(device.taps, [])

    def test_wrong_element_never_clicked(self):
        bot,device=self.bot(self.stable(('team_unmet','fire'),('roster',('ice',1050,220))))
        self.assertEqual(bot.run()['reason_code'],'roster_element_mismatch')
        self.assertNotIn((1050,220),device.taps)

    def test_filter_selects_required_element_and_removes_multiple_others(self):
        bot,device=self.bot(self.stable(('team_unmet','fire'),
            ('roster_filter',('fire',1057,92)),('roster_filter_choose',('fire',524,197)),
            ('roster_filter_trim',('fire',591,197)),('roster_filter_trim',('fire',726,197)),
            ('roster_filter_close',('fire',1057,92)),('roster_apply',('fire',954,279)),
            ('roster_place',('fire',437,431)),'team_ready','battle','clear','result','prepare'))
        self.assertEqual(bot.run()['status'],'completed')
        self.assertEqual(device.taps.count((591,197)),1)
        self.assertEqual(device.taps.count((726,197)),1)

    def test_story_skip_can_repeat_after_confirmation(self):
        bot,device=self.bot(self.stable('team_ready','skip','skip_confirm','skip','skip_confirm',
                                       'battle','clear','result','prepare'))
        self.assertEqual(bot.run()['status'],'completed')
        self.assertEqual(device.taps.count((STATES.index('skip')+1,100)),2)

    def test_roster_without_remembered_condition_never_clicked(self):
        bot,device=self.bot([('roster',('fire',1050,220))])
        self.assertEqual(bot.run()['reason_code'],'roster_without_condition')
        self.assertEqual(device.taps,[])

    def test_selection_requires_condition_verification(self):
        bot,device=self.bot(self.stable(('team_unmet','fire'),('roster',('fire',1050,220)),
                                       ('roster_apply',('fire',970,220)),
                                       ('roster_place',('fire',437,431)),
                                       ('team_unmet','fire')))
        self.assertEqual(bot.run()['reason_code'],'party_edit_failed')
        self.assertEqual(device.taps.count((1050,220)),1)
        self.assertNotIn((STATES.index('team_ready')+1,100),device.taps)

    def test_roster_apply_rechecks_element_before_plus(self):
        bot,device=self.bot(self.stable(('team_unmet','fire'),('roster',('fire',1050,220)),
                                       ('roster_apply',('ice',970,220))))
        self.assertEqual(bot.run()['reason_code'],'roster_element_mismatch')
        self.assertNotIn((970,220),device.taps)

    def test_roster_selection_without_plus_is_not_a_successful_edit(self):
        bot,device=self.bot(self.stable(('team_unmet','fire'),('roster',('fire',1050,220)),
                                       'team_ready'))
        self.assertEqual(bot.run()['status'],'failed')
        self.assertNotIn((STATES.index('team_ready')+1,100),device.taps)

    def test_team_condition_has_time_to_refresh_after_plus(self):
        bot,device=self.bot(self.stable(('team_unmet','fire'),('roster',('fire',1050,220)),
            ('roster_apply',('fire',970,220)),('roster_place',('fire',437,431)),
            ('team_unmet','fire'),'team_ready',
            'battle','clear','result','prepare'))
        self.assertEqual(bot.run()['status'],'completed')
        self.assertEqual(device.taps.count((970,220)),1)

    def test_placement_cannot_change_the_remembered_element(self):
        bot,device=self.bot(self.stable(('team_unmet','fire'),('roster',('fire',1050,220)),
            ('roster_apply',('fire',970,220)),('roster_place',('ice',437,431))))
        self.assertEqual(bot.run()['reason_code'],'roster_element_mismatch')
        self.assertNotIn((437,431),device.taps)

    def test_unknown_screen_repeats_center_then_resumes(self):
        bot, device = self.bot([None] * 29 + self.stable('result', 'prepare'))
        self.assertEqual(bot.run()['completed_runs'], 1)
        self.assertGreaterEqual(device.taps.count((640, 360)), 2)
        self.assertEqual(device.taps[-1], (STATES.index('result') + 1, 100))

    def test_center_is_cancelled_when_new_frame_is_recognized(self):
        bot, device = self.bot(['battle'])
        self.assertFalse(bot._guarded_tap((None, None), (640, 360)))
        self.assertFalse(device.taps)

    def test_prepare_retries_then_enters_supporter_screen(self):
        bot, device = self.bot(['prepare'] * 23 + self.stable('team_select', 'team_ready',
                                                              'battle', 'result', 'prepare'))
        self.assertEqual(bot.run()['completed_runs'], 1)
        self.assertEqual(device.taps.count((STATES.index('prepare') + 1, 100)), 2)

    def test_start_is_not_retried_if_battle_loading_stalls(self):
        bot,device=self.bot(['team_ready'],battle_timeout=10)
        self.assertEqual(bot.run()['reason_code'],'battle_timeout')
        self.assertEqual(device.taps,[(STATES.index('team_ready')+1,100)])

    def test_battle_poll_timeout_is_bounded_and_does_not_click(self):
        bot,device=self.bot(['battle'],battle_timeout=10,poll_seconds=2)
        self.assertEqual(bot.run()['reason_code'],'battle_timeout')
        self.assertEqual(device.taps,[])
        self.assertGreaterEqual(self.now,10)
        self.assertLess(self.now,15)

    def test_guard_rejects_changed_candidate(self):
        bot,device=self.bot([('roster',('fire',1050,220)),('roster',('ice',1050,220))])
        device.index=1
        self.assertFalse(bot._guarded_tap(('roster',('fire',1050,220))))
        self.assertEqual(device.taps,[])

    def test_stop_before_run_and_after_mode_clear_compatibility(self):
        bot,device=self.bot(['prepare'])
        bot.set_user_action('stop')
        self.assertEqual(bot.run()['status'],'stopped')
        self.assertEqual(device.index,0)
        self.assertEqual(bot.get_stats()['completed_runs'],0)

    def test_pause_during_guard_invalidates_frame(self):
        bot,device=self.bot(['team_ready'])
        device.on_capture=bot.pause
        self.on_sleep=bot.resume
        self.assertFalse(bot._guarded_tap(('team_ready',None)))
        self.assertEqual(device.taps,[])

    def test_stop_while_paused(self):
        bot,device=self.bot(['prepare'])
        bot.pause()
        self.on_sleep=bot.stop
        self.assertEqual(bot.run()['status'],'stopped')
        self.assertEqual(device.taps,[])

    def test_invalid_capture_writes_json_diagnostic_and_never_clicks(self):
        bot,device=self.bot(['prepare'])
        device.frames=[np.zeros((1080,1920,3),np.uint8)]
        with patch('src.episode_bot.logger.exception'):
            result=bot.run()
        self.assertEqual(result['reason_code'],'invalid_capture_size')
        self.assertEqual(device.taps,[])
        self.assertTrue((Path(self.temp.name)/'episode_failure.json').exists())

    def test_clear_alone_does_not_count_a_completion(self):
        bot,device=self.bot(['clear'])
        result=bot.run()
        self.assertEqual(result['status'],'failed')
        self.assertEqual(result['completed_runs'],0)
        self.assertEqual(len(device.taps),3)

    def test_second_episode_restarts_from_prepare(self):
        sequence=self.stable('team_ready','battle','clear','result')
        sequence+=['prepare']*5
        sequence+=self.stable('team_select','team_ready','battle','clear','result','prepare')
        bot,device=self.bot(sequence,max_runs=2)
        self.assertEqual(bot.run()['completed_runs'],2)
        self.assertEqual(device.taps.count((STATES.index('team_ready')+1,100)),2)


if __name__=='__main__':
    unittest.main()
