import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src import i18n
from src.episode_bot import EpisodeBot
from src.gui import SessionView


class EpisodeSessionTests(unittest.TestCase):
    def setUp(self):
        i18n.set_language('ko', persist=False)
        self.view = view = object.__new__(SessionView)
        view.name = 'episode test'
        view.current_mode = 'episode'
        view.is_running = True
        view.was_stopped_by_user = False
        view.bot_thread = None
        view.adb_controller = object()
        view.runtime_dir = 'test_runtime'
        view.debug_mode_var = Mock(get=Mock(return_value=False))
        view.episode_poll_seconds_var = Mock(get=Mock(return_value='2'))
        view.episode_poll_entry = Mock()
        view.episode_max_runs_var = Mock(get=Mock(return_value='100'))
        view.episode_max_runs_entry = Mock()
        view.bot = SimpleNamespace(
            is_paused=False, stats={'completed_runs': 2},
            pause=Mock(), resume=Mock(), stop=Mock(), run=Mock())
        view.app = SimpleNamespace(is_closing=False)
        view.root = Mock()
        view.log = Mock()
        view._episode_status_raw = '진행 중'
        view._last_episode_stats = {'completed_runs': 2}
        for name in ('episode_start_btn', 'episode_stop_btn', 'episode_pause_btn',
                     'episode_resume_btn', 'episode_status_label', 'pause_label',
                     'pause_btn', 'resume_btn'):
            setattr(view, name, Mock())
        view._set_running_ui = Mock()
        view._play_complete_sound = Mock()
        view._play_stopped_sound = Mock()
        view._save_failure_report = Mock()

    def test_stop_retains_lock_and_blocks_other_modes_until_worker_finishes(self):
        view = self.view
        view._stop_bot()
        self.assertTrue(view.is_running)
        view.bot.stop.assert_called_once()
        view.episode_start_btn.config.assert_called_with(state=tk.DISABLED)
        view.episode_stop_btn.config.assert_called_with(state=tk.DISABLED)
        view.episode_pause_btn.config.assert_called_with(state=tk.DISABLED)
        view.episode_resume_btn.config.assert_called_with(state=tk.DISABLED)
        with patch('src.gui.EpisodeBot') as episode, patch('src.gui.PenguinBot') as penguin:
            view._start_episode_bot()
            view._start_penguin_bot()
            view._start_bot()
            episode.assert_not_called()
            penguin.assert_not_called()
        view._set_running_ui.assert_not_called()

    def test_pause_resume_and_close_use_episode_api(self):
        view = self.view
        view._pause_bot()
        view.bot.pause.assert_called_once()
        view.bot.is_paused = True
        view._update_episode_controls()
        view.episode_pause_btn.config.assert_called_with(state=tk.DISABLED)
        view.episode_resume_btn.config.assert_called_with(state=tk.NORMAL)
        view._resume_bot()
        view.bot.resume.assert_called_once()
        view.request_stop_for_close()
        view.bot.stop.assert_called_once()

    def test_stopping_cannot_be_resumed(self):
        self.view._stop_bot()
        self.view._pause_bot()
        self.view._resume_bot()
        self.view.bot.pause.assert_not_called()
        self.view.bot.resume.assert_not_called()

    def test_stats_refresh_uses_episode_stats_without_shop_api(self):
        view = self.view
        view._update_running_state()
        self.assertEqual(view._last_episode_stats, {'completed_runs': 2})
        self.assertIn('완료 2회', view.episode_status_label.config.call_args.kwargs['text'])
        view.root.after.assert_called_once_with(500, view._update_running_state)

    def test_start_passes_existing_controller_and_locks_session(self):
        view = self.view
        view.is_running = False
        with patch('src.gui.EpisodeBot', return_value=view.bot) as factory, \
                patch('src.gui.threading.Thread') as thread:
            view._start_episode_bot()
        factory.assert_called_once_with(view.adb_controller, debug_mode=False, runtime_dir='test_runtime', poll_seconds=2.0, max_runs=100)
        thread.return_value.start.assert_called_once()
        self.assertTrue(view.is_running)
        self.assertEqual(view.current_mode, 'episode')
        view._set_running_ui.assert_called_once_with(True)

    def test_invalid_poll_interval_never_constructs_or_starts_bot(self):
        view = self.view
        view.is_running = False
        for value in ('', 'abc', '0', '0.5', '31', '-2', 'nan', 'inf'):
            with self.subTest(value=value), patch('src.gui.EpisodeBot') as factory, \
                    patch('src.gui.threading.Thread') as thread, \
                    patch('src.gui.messagebox.showerror') as error:
                view.episode_poll_seconds_var.get.return_value = value
                view._start_episode_bot()
                factory.assert_not_called()
                thread.assert_not_called()
                error.assert_called_once()
                self.assertFalse(view.is_running)

    def test_poll_interval_boundaries_and_fraction_are_passed_to_bot(self):
        view = self.view
        for value in ('1', '30', '2.5'):
            with self.subTest(value=value), patch('src.gui.EpisodeBot', return_value=view.bot) as factory, \
                    patch('src.gui.threading.Thread') as thread:
                view.is_running = False
                view.bot_thread = None
                view.episode_poll_seconds_var.get.return_value = value
                view._start_episode_bot()
                self.assertEqual(factory.call_args.kwargs['poll_seconds'], float(value))
                thread.return_value.start.assert_called_once()

    def test_run_count_requires_an_integer_in_range(self):
        view = self.view
        view.is_running = False
        for value in ('', 'abc', '0', '1.5', '1001', '-1'):
            with self.subTest(value=value), patch('src.gui.EpisodeBot') as factory, \
                    patch('src.gui.messagebox.showerror') as error:
                view.episode_max_runs_var.get.return_value = value
                view._start_episode_bot()
                factory.assert_not_called()
                error.assert_called_once()
        for value in ('1', '1000'):
            with self.subTest(value=value), patch('src.gui.EpisodeBot', return_value=view.bot) as factory, \
                    patch('src.gui.threading.Thread'):
                view.is_running = False
                view.bot_thread = None
                view.episode_max_runs_var.get.return_value = value
                view._start_episode_bot()
                self.assertEqual(factory.call_args.kwargs['max_runs'], int(value))

    def test_all_other_modes_reject_an_episode_worker_still_exiting(self):
        view = self.view
        view.is_running = False
        view.bot_thread = Mock(is_alive=Mock(return_value=True))
        for start in (view._start_bot, view._start_penguin_bot, view._start_chaos_bot,
                      view._start_arena_bot, view._start_episode_bot):
            with self.subTest(start=start.__name__), patch('src.gui.messagebox.showerror') as error:
                start()
                error.assert_not_called()
                self.assertFalse(view.is_running)

    def test_start_rejects_unfinished_worker_and_disconnected_device(self):
        view = self.view
        view.is_running = False
        view.bot_thread = Mock(is_alive=Mock(return_value=True))
        with patch('src.gui.EpisodeBot') as factory, patch('src.gui.messagebox.showerror') as error:
            view._start_episode_bot()
            factory.assert_not_called()
            error.assert_not_called()
            view.bot_thread = None
            view.adb_controller = None
            view._start_episode_bot()
            factory.assert_not_called()
            error.assert_called_once()

    def test_thread_start_error_restores_controls(self):
        view = self.view
        view.is_running = False
        with patch('src.gui.EpisodeBot', return_value=view.bot), \
                patch('src.gui.threading.Thread') as thread, \
                patch('src.gui.messagebox.showerror'):
            thread.return_value.start.side_effect = RuntimeError('thread unavailable')
            view._start_episode_bot()
        self.assertFalse(view.is_running)
        view._set_running_ui.assert_called_with(False)
        self.assertEqual(view._episode_status_raw, '실행 실패')

    def test_worker_exception_reports_failure_and_restores_controls(self):
        view = self.view
        view.bot.run.side_effect = RuntimeError('test failure')
        with patch('src.gui.logger.exception'):
            view._run_episode_bot()
        view._save_failure_report.assert_called_once_with(
            {'status': 'failed', 'reason': 'test failure', 'completed_runs': 2})
        delay, finish = view.root.after.call_args.args
        self.assertEqual(delay, 0)
        finish()
        self.assertFalse(view.is_running)
        view._set_running_ui.assert_called_once_with(False)
        view._play_complete_sound.assert_not_called()
        view._play_stopped_sound.assert_called_once()

    def test_completion_sound_only_for_success(self):
        self.view._finish_episode_run({'status': 'completed', 'completed_runs': 4})
        self.assertFalse(self.view.is_running)
        self.view._play_complete_sound.assert_called_once()
        self.view._play_stopped_sound.assert_not_called()

    def test_completed_episode_session_can_be_closed_after_mode_is_cleared(self):
        view = self.view
        view.bot = EpisodeBot(view.adb_controller, observer=object())
        view._set_running_ui.side_effect = lambda running: setattr(view, 'current_mode', None)
        view._finish_episode_run({'status': 'completed', 'completed_runs': 4})
        self.assertIsNone(view.current_mode)
        view.request_stop_for_close()
        self.assertTrue(view.bot._stop.is_set())
        self.assertFalse(view.is_running)

    def test_start_button_tracks_connection_and_other_running_modes(self):
        view = self.view
        view.is_running = False
        view._update_episode_controls()
        view.episode_start_btn.config.assert_called_with(state=tk.NORMAL)
        view.episode_poll_entry.config.assert_called_with(state=tk.NORMAL)
        view.adb_controller = None
        view._update_episode_controls()
        view.episode_start_btn.config.assert_called_with(state=tk.DISABLED)
        view.adb_controller = object()
        view.is_running = True
        view.current_mode = 'shop'
        view._update_episode_controls()
        view.episode_start_btn.config.assert_called_with(state=tk.DISABLED)
        view.episode_stop_btn.config.assert_called_with(state=tk.DISABLED)
        view.episode_poll_entry.config.assert_called_with(state=tk.DISABLED)


if __name__ == '__main__':
    unittest.main()
