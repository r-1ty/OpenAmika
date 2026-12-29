"""Server side of the microphone modes (push-to-talk / wake) and the pet's global hotkey chord parsing.
DialogSession is reused from test_api_carry's AST-extracted class (no speech stack needed)."""
import asyncio
import unittest

from tests.test_api_carry import FRAME, VAD, frames, new_session


class PushToTalkTests(unittest.IsolatedAsyncioTestCase):
    async def test_ptt_holds_off_vad_commit_and_commits_once_on_release(self):
        s = new_session()
        await s.ptt_down()
        self.assertTrue(s._ptt_held)
        await frames(s, 20, 0.9)                     # speech
        self.assertEqual(s._state, "SPEAKING")
        await frames(s, 30, 0.0)                     # long silence, but the button is still held
        self.assertEqual(s._state, "SHORT_PAUSE")
        self.assertIsNone(s._committed_turn_id)      # VAD did not auto-commit while held
        await s.ptt_up()
        self.assertFalse(s._ptt_held)
        self.assertIsNotNone(s._committed_turn_id)   # releasing committed the utterance
        self.assertEqual(s._state, "POST_COMMIT")
        first = s._committed_turn_id
        await s.ptt_up()                             # a duplicate release is a no-op
        self.assertEqual(s._committed_turn_id, first)

    async def test_ptt_release_without_speech_commits_nothing(self):
        s = new_session()
        await s.ptt_down()
        await s.ptt_up()
        self.assertIsNone(s._committed_turn_id)
        self.assertEqual(s._state, "IDLE")

    async def test_a_new_press_discards_an_unfinished_utterance(self):
        s = new_session()
        await s.ptt_down()
        await frames(s, 20, 0.9)
        self.assertEqual(s._state, "SPEAKING")
        self.assertTrue(s._speech_frames)
        await s.ptt_down()                           # pressed again mid-utterance
        self.assertEqual(s._state, "IDLE")
        self.assertEqual(s._speech_frames, [])
        self.assertTrue(s._ptt_held)

    async def test_stop_clears_the_held_flag_so_release_does_not_commit_again(self):
        s = new_session()
        await s.ptt_down()
        await frames(s, 20, 0.9)
        await s.force_stop()
        self.assertFalse(s._ptt_held)
        self.assertIsNotNone(s._committed_turn_id)
        committed = s._committed_turn_id
        await s.ptt_up()
        self.assertEqual(s._committed_turn_id, committed)

    async def test_wake_detected_starts_clean(self):
        s = new_session()
        s._leftover.extend(b"\x00\x01")
        await frames(s, 20, 0.9)
        await s.wake_detected()
        self.assertFalse(s._ptt_held)
        self.assertEqual(len(s._leftover), 0)
        self.assertEqual(s._state, "IDLE")


class HotkeySpecTests(unittest.TestCase):
    def test_chord_parsing(self):
        import os
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root))
        import importlib.util
        spec = importlib.util.spec_from_file_location("openamika_pet_hotkey", root / "pet.py")
        pet = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pet)
        self.assertEqual(pet.ptt_hotkey_spec("ctrl+alt+space"), ({"ctrl", "alt"}, "space"))
        self.assertEqual(pet.ptt_hotkey_spec("shift+v"), ({"shift"}, "v"))
        self.assertIsNone(pet.ptt_hotkey_spec("space"))
        self.assertIsNone(pet.ptt_hotkey_spec("ctrl+alt+escape"))
        old = os.environ.pop("AMIKA_PTT_HOTKEY", None)
        try:
            self.assertEqual(pet.ptt_hotkey_spec(), ({"ctrl", "alt"}, "space"))
            os.environ["AMIKA_PTT_HOTKEY"] = "alt+b"
            self.assertEqual(pet.ptt_hotkey_spec(), ({"alt"}, "b"))
        finally:
            os.environ.pop("AMIKA_PTT_HOTKEY", None)
            if old is not None:
                os.environ["AMIKA_PTT_HOTKEY"] = old
