"""
Alarm sounds and pop-up warnings for FireScope.

    Level 2  -> two-tone chime (once) + pop-up "Go back and check the kitchen"
    Level 3+ -> evacuation alarm (8 s), repeated as a reminder every 60 s while the danger lasts,
                + pop-up. On macOS the pop-up is a notification banner, so it does not steal focus
                from the video window (use dialog=True for a blocking-style alert box instead).

The evacuation sound uses the standard "temporal-3" fire-alarm pattern used by
building fire alarms and smoke alarms in North America (three 0.5 s beeps,
then a 1.5 s pause, repeated), at about 3 kHz.

Test it on its own:
    python alarm.py            # plays the chime, then the evacuation alarm, with pop-ups
"""
import os
import shutil
import time
import subprocess
import sys
import threading
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOUND_DIR = os.path.join(HERE, "outputs", "sounds")
RATE = 22050


def _write_wav(path, samples):
    data = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(data.tobytes())


def _tone(freq, sec, harsh=False):
    t = np.arange(int(RATE * sec)) / RATE
    s = np.sin(2 * np.pi * freq * t)
    if harsh:                                   # add a square-wave edge: sounds like a real alarm
        s = 0.55 * s + 0.45 * np.sign(s)
    ramp = min(len(t) // 10, int(RATE * 0.01))  # 10 ms fade, no clicks
    env = np.ones_like(t)
    if ramp:
        env[:ramp] = np.linspace(0, 1, ramp)
        env[-ramp:] = np.linspace(1, 0, ramp)
    return s * env


def _silence(sec):
    return np.zeros(int(RATE * sec))


def make_sounds():
    """Create the two sound files once (in outputs/sounds/, not uploaded to GitHub)."""
    os.makedirs(SOUND_DIR, exist_ok=True)
    evac = os.path.join(SOUND_DIR, "evacuate_temporal3.wav")
    chime = os.path.join(SOUND_DIR, "check_chime.wav")
    if not os.path.exists(evac):
        beep = _tone(3100, 0.5, harsh=True) * 0.8
        cycle = np.concatenate([beep, _silence(0.5), beep, _silence(0.5), beep, _silence(1.5)])
        _write_wav(evac, np.tile(cycle, 2))          # 8 s, replayed while the danger lasts
    if not os.path.exists(chime):
        ding, dong = _tone(880, 0.35) * 0.7, _tone(660, 0.5) * 0.7
        _write_wav(chime, np.concatenate([ding, dong, _silence(0.3), ding, dong]))
    return evac, chime


class Alarm:
    """Call update(level) once per frame. Escalation triggers sound + pop-up;
    the evacuation sound keeps looping while the level stays at 3 or 4."""

    def __init__(self, sound=True, popup=True, emergency_number="911", evac_level=3, check_level=2,
                 reminder_sec=60.0, dialog=False):
        self.sound, self.popup = sound, popup
        self.reminder_sec, self.dialog = reminder_sec, dialog
        self.last_ring = 0.0
        self.number = emergency_number
        self.evac_level, self.check_level = evac_level, check_level
        self.evac_wav, self.chime_wav = make_sounds()
        self.proc = None            # running sound player (macOS / Linux)
        self.alerted = 0            # highest level already announced in this event
        self.player = self._find_player()

    # ---------- sound ----------
    @staticmethod
    def _find_player():
        if sys.platform == "darwin" and shutil.which("afplay"):
            return ["afplay"]
        if sys.platform.startswith("linux"):
            for p in (["paplay"], ["aplay", "-q"]):
                if shutil.which(p[0]):
                    return p
        return None                 # Windows uses winsound; otherwise terminal bell

    def _play(self, path, loop=False):
        if not self.sound:
            return
        if sys.platform == "win32":
            import winsound
            flags = winsound.SND_FILENAME | winsound.SND_ASYNC | (winsound.SND_LOOP if loop else 0)
            winsound.PlaySound(path, flags)
        elif self.player:
            self.proc = subprocess.Popen(self.player + [path], stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
        else:
            print("\a", end="", flush=True)

    def _stop_sound(self):
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(None, 0)
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None

    # ---------- pop-up ----------
    def _popup(self, title, message, critical):
        if not self.popup:
            return
        if sys.platform == "darwin":
            if self.dialog:
                kind = "critical" if critical else "warning"
                script = (f'display alert "{title}" message "{message}" as {kind} '
                          f'buttons {{"OK"}} default button "OK" giving up after 120')
            else:   # banner in the corner: does not take focus away from the video
                script = f'display notification "{message}" with title "{title}"'

            subprocess.Popen(["osascript", "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif sys.platform == "win32":
            import ctypes
            flags = 0x10 if critical else 0x30           # MB_ICONERROR / MB_ICONWARNING
            threading.Thread(target=ctypes.windll.user32.MessageBoxW,
                             args=(0, message, title, flags | 0x40000), daemon=True).start()  # topmost
        elif shutil.which("notify-send"):
            subprocess.Popen(["notify-send", "-u", "critical" if critical else "normal", title, message])
        print(f"\n*** {title}: {message} ***\n")

    # ---------- main entry ----------
    def toggle_mute(self):
        self.sound = not self.sound
        if not self.sound:
            self._stop_sound()
        print("Alarm sound", "ON" if self.sound else "OFF (muted)")
        return self.sound

    def update(self, level, where="the kitchen"):
        now = time.time()
        if level >= self.evac_level:
            if self.alerted < level:
                self._stop_sound()
                self._play(self.evac_wav)
                self.last_ring = now
                if level >= 4:
                    self._popup("FIRE EMERGENCY - LEVEL 4",
                                f"The room is on fire. Get everyone out now and call {self.number}. "
                                f"Do not go back inside.", critical=True)
                else:
                    self._popup("FIRE - LEVEL 3 - EVACUATE",
                                f"Fire is spreading in {where}. Leave by the nearest exit, close doors "
                                f"behind you, and call {self.number}.", critical=True)
                self.alerted = level
            elif now - self.last_ring > self.reminder_sec and (self.proc is None or self.proc.poll() is not None):
                self._play(self.evac_wav)                # reminder while the fire is still there
                self.last_ring = now
        elif level >= self.check_level:
            if self.alerted >= self.evac_level:
                self._stop_sound()                       # danger dropped from 3+ to 2
            if self.alerted < level:
                self._play(self.chime_wav)
                self._popup("FireScope - Level 2 warning",
                            f"There is a fire in {where} and nobody is watching it, or it is growing. "
                            f"Go back and put it out (cover a pan with a lid; never water on oil).",
                            critical=False)
                self.alerted = level
        else:
            if self.alerted >= self.evac_level:
                self._stop_sound()
            if level == 0:
                self.alerted = 0                         # event over: re-arm for the next fire

    def close(self):
        self._stop_sound()


if __name__ == "__main__":
    import time
    a = Alarm()
    print("Level 2 test (chime + pop-up)...")
    a.update(2)
    time.sleep(4)
    print("Level 3 test (evacuation alarm + pop-up) for 9 seconds...")
    a.update(3)
    time.sleep(9)
    a.close()
    print("Done.")
