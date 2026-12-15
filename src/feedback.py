"""Feedback-ul live: reguli deterministe pe unghiuri și poziții, cu praguri calibrate pe KIMORE.

Nu intră în scorul clinic. Spune persoanei, în timpul exercițiului, ce să corecteze.

Fluxul, cadru cu cadru (aceeași logică e portată în Kotlin, android/.../pose/Feedback.kt):
1. Numărătoarea de 5 secunde: cadrele bune devin poziția de start (mediana fiecărei măsuri).
2. După start, fiecare cadru dă măsurile (frame_measures); la finalul unei repetări, RepCounter dă repetarea.
3. Regulile „rep” se verifică la fiecare repetare (sună la rep_needed din ultimele 3), regulile „hold” continuu
   (sună dacă abaterea de la start ține hold_s secunde). Dintre regulile care sună, se spune una singură:
   cea mai importantă care n-a fost spusă de curând.
4. O regulă cu give_up_after se spune o dată, apoi așteaptă: dacă următoarele give_up_after repetări sunt tot
   greșite, se mai spune de `reminders` ori, apoi persoana face cât poate și regula tace până la final; dacă o
   repetare e corectă, regula pornește din nou.
5. După „Bine, așa!”, dacă greșeala revine, mesajul se spune imediat (nu se mai așteaptă repeat_s).
6. O regulă cu once se spune o singură dată și tace până când persoana se corectează („Bine, așa!”). Cu relapse,
   dacă după corectare greșeala revine, se spune mesajul regulii relapse (ex. oboseala), apoi iar se așteaptă corectarea.
"""
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.features import compute_angles

ROOT = Path(__file__).resolve().parents[1]
RULES_FILE = ROOT / "config" / "feedback.json"
GOOD_JOB = "Bine, așa!"
HISTORY_S = 20.0  # cât din trecut se păstrează pentru repetarea în curs
RATIO_FLOOR = 1.0  # range_ratio: mișcarea de referință contează cel puțin atât (în unitatea ei), ca să nu împărțim la zero
ROTATIONS = {"shoulder_rotation", "pelvis_rotation"}  # unghiuri pe cerc: diferențele se calculează între -180° și 180°
SUMMARY_SKIP = {"fatigue"}
PATTERN_KINDS = {"too_fast", "fatigue"}  # reguli care cer mereu 2 repetări greșite din 3  # regulile spuse live, dar care nu intră în „Ce poți îmbunătăți”


def frame_measures(joints):
    """Măsurile pentru reguli, din articulații în axele comune ({nume: cadre × 3}). Întoarce {nume: cadre}.

    Unghiurile sunt în grade, distanțele în centimetri.
    """
    angles = compute_angles(joints)
    shoulders = (joints["shoulder_L"] + joints["shoulder_R"]) / 2
    hips = (joints["hip_L"] + joints["hip_R"]) / 2
    ankles = (joints["ankle_L"] + joints["ankle_R"]) / 2
    wrists = (joints["wrist_L"] + joints["wrist_R"]) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        knee_ratio = (joints["knee_L"][:, 0] - joints["knee_R"][:, 0]) / (joints["ankle_L"][:, 0] - joints["ankle_R"][:, 0])
    return {
        "shoulder": angles["shoulder_mean"].to_numpy(),  # unghiul braț–trunchi, media stânga/dreapta
        "shoulder_diff": (angles["shoulder_L"] - angles["shoulder_R"]).abs().to_numpy(),
        "elbow": np.fmin(angles["elbow_L"], angles["elbow_R"]).to_numpy(),  # cotul mai îndoit dintre cele două
        "tilt": angles["trunk_tilt"].to_numpy(),  # înclinarea laterală, pozitiv spre stânga persoanei
        "lean": angles["trunk_lean"].to_numpy(),  # aplecarea, pozitiv spre cameră (în față)
        "pelvis_shift": 100 * (hips[:, 0] - ankles[:, 0]),  # bazinul față de glezne, lateral
        "shoulder_rotation": angles["shoulder_rotation"].to_numpy(),
        "pelvis_rotation": angles["pelvis_rotation"].to_numpy(),
        "wrist_height": 100 * (wrists[:, 1] - shoulders[:, 1]),  # mâinile față de umeri, pe verticală
        "knee": angles["knee_flexion_mean"].to_numpy(),
        "knee_diff": (angles["knee_flexion_L"] - angles["knee_flexion_R"]).abs().to_numpy(),
        "knee_ratio": knee_ratio,  # distanța dintre genunchi / distanța dintre glezne (sub 1: genunchii se strâng)
    }


MEASURES = list(frame_measures({name: np.zeros((1, 3)) for name in [
    "shoulder_L", "shoulder_R", "elbow_L", "elbow_R", "wrist_L", "wrist_R", "hip_L", "hip_R",
    "knee_L", "knee_R", "ankle_L", "ankle_R"]}))


def image_measures(image_kp):
    """Măsurile din imagine (punctele unui cadru, 33 × ≥2, coordonate 0–1): unde sunt umerii și bazinul pe lățimea
    imaginii, în procente. Pozițiile 3D sunt față de mijlocul bazinului, deci o deplasare laterală se vede doar față de
    altceva; gleznele sunt prea prost estimate (se „mută” cu corpul când tălpile se văd slab), camera stă pe loc."""
    image = np.asarray(image_kp, dtype=float)
    return {"shoulder_x": 100 * (image[11, 0] + image[12, 0]) / 2, "pelvis_x": 100 * (image[23, 0] + image[24, 0]) / 2}


IMAGE_MEASURES = list(image_measures(np.zeros((33, 4))))


def load_rules(exercise, path=RULES_FILE):
    """Regulile exercițiului și setările comune, din config/feedback.json (scris de calibrare)."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    return config["settings"], config["exercises"][str(exercise)] + general_rules(config, exercise)


def general_rules(config, exercise):
    """Regulile comune tuturor exercițiilor, fără cele care au exercițiul în `except`."""
    return [r for r in config["general"] if int(exercise) not in r.get("except", [])]


@dataclass
class RepTimes:
    """O repetare, în secunde: începutul (valea), vârful, momentul anunțului; amplitudinea în grade."""
    start: float
    peak: float
    end: float
    amplitude: float


@dataclass
class FeedbackEngine:
    rules: list
    settings: dict
    baseline: dict | None = None
    trace: dict = field(default_factory=dict)  # valorile măsurate pe regulă (pentru calibrare)
    counts: dict = field(default_factory=dict)  # de câte ori a sunat fiecare regulă (pentru rezumat)

    def __post_init__(self):
        self.rules = [r for r in self.rules if r.get("enabled", True)]
        self._history = deque()  # (t, măsuri)
        self._recent = {r["id"]: deque(maxlen=3) for r in self.rules}  # greșit/corect la ultimele repetări
        self._held_since = {}
        self._spoken_at = {}
        self._last_message_t = -np.inf
        self._last_rep_t = None
        self._amplitudes = []
        self._corrected = set()  # reguli care au sunat și așteaptă un „Bine, așa!”
        self._waiting = {}  # reguli cu give_up_after spuse de curând: câte repetări greșite au urmat
        self._given_up = set()  # reguli ignorate de persoană: tac până la finalul sesiunii
        self._reminded = {}  # reguli cu reminders: câte amintiri s-au dat deja
        self._silenced = set()  # reguli cu once spuse: tac până când persoana se corectează
        self._fixed = set()  # reguli cu relapse corectate („Bine, așa!”): dacă greșeala revine, se spune relapse

    # Poziția de start
    def set_baseline(self, frames):
        """frames: lista de măsuri din numărătoare (doar cadrele bune). Mediana fiecărei măsuri."""
        values = {m: [f[m] for f in frames if np.isfinite(f.get(m, np.nan))] for m in MEASURES + IMAGE_MEASURES}
        self.baseline = {m: float(np.median(v)) if v else np.nan for m, v in values.items()}

    def _value(self, rule, raw):
        if rule.get("relative") and self.baseline is not None:
            difference = raw - self.baseline[rule["measure"]]
            if rule["measure"] in ROTATIONS:
                difference = (difference + 180) % 360 - 180
            return difference
        return raw

    # Pe cadru
    def update(self, t, measures, rep=None):
        """measures: {măsură: valoare} pentru un cadru bun, sau None pentru un cadru respins.
        rep: RepTimes dacă tocmai s-a încheiat o repetare. Întoarce mesajul de spus sau None."""
        if self._last_rep_t is None:
            self._last_rep_t = t
        if measures is not None:
            self._history.append((t, measures))
        while self._history and self._history[0][0] < t - HISTORY_S:
            self._history.popleft()

        alerts = []
        for rule in self.rules:
            kind = rule["kind"]
            if kind == "hold":
                alerts += self._check_hold(rule, t, measures)
            elif kind == "idle":
                if t - self._last_rep_t >= rule["threshold"]:
                    alerts.append(rule)
                    self._last_rep_t = t  # următorul îndemn abia după încă o pauză întreagă
        if rep is not None:
            self._last_rep_t = t
            self._amplitudes.append(rep.amplitude)
            for rule in self.rules:
                alerts += self._check_rep(rule, rep)
        return self._choose(t, alerts)

    def _check_hold(self, rule, t, measures):
        if measures is None or self.baseline is None:
            self._held_since.pop(rule["id"], None)
            return []
        deviation = abs(self._value(rule, measures[rule["measure"]]))
        if not np.isfinite(deviation):
            return []
        self.trace.setdefault(rule["id"], []).append((t, deviation))
        if "threshold" not in rule or deviation <= rule["threshold"]:
            self._held_since.pop(rule["id"], None)
            return []
        since = self._held_since.setdefault(rule["id"], t)
        return [rule] if t - since >= self.settings["hold_s"] else []

    def _rep_stat(self, rule, rep):
        window = [(t, m[rule["measure"]]) for t, m in self._history if rep.start <= t <= rep.end]
        window = [(t, v) for t, v in window if np.isfinite(v)]
        if not window:
            return np.nan
        times = np.array([t for t, _ in window])
        values = np.array([self._value(rule, v) for _, v in window])
        stat = rule["stat"]
        if stat == "range_ratio":  # cât s-a mișcat o măsură față de alta (ex. umerii față de bazin, lateral)
            other = [m[rule["over"]] for t, m in self._history if rep.start <= t <= rep.end and np.isfinite(m[rule["over"]])]
            if not other:
                return np.nan
            return float((values.max() - values.min()) / max(max(other) - min(other), RATIO_FLOOR))
        if stat == "peak":
            return float(values[np.argmin(np.abs(times - rep.peak))])
        if stat == "min":
            return float(values.min())
        if stat == "median":
            return float(np.median(values))
        if stat == "max":
            return float(values.max())
        if stat == "range":
            return float(values.max() - values.min())
        if len(self._amplitudes) < 2:
            return np.nan  # prima repetare pornește din centru: „cealaltă parte” nu e încă o înclinare reală
        # Mișcări stânga-dreapta: valea repetării e o parte, vârful e cealaltă (față de start, cu semn).
        one_side = float(values[np.argmin(np.abs(times - rep.peak))])
        other_side = float(-values[np.argmin(np.abs(times - rep.start))])
        if stat == "both_sides":
            return min(one_side, other_side)
        if stat == "sides_diff":
            return abs(one_side - other_side)
        raise ValueError(f"stat necunoscut: {stat}")

    def _check_rep(self, rule, rep):
        kind = rule["kind"]
        if kind == "rep":
            value = self._rep_stat(rule, rep)
            if not np.isfinite(value):
                return []
            self.trace.setdefault(rule["id"], []).append((rep.end, value))
            if "threshold" not in rule:
                return []
            wrong = value < rule["threshold"] if rule["bad"] == "low" else value > rule["threshold"]
        elif kind == "too_fast":
            # Implicit: durata urcării (vale → vârf), prea scurtă. stat speed: viteza ei (grade pe secundă), prea mare;
            # la genuflexiuni, o coborâre adâncă și rapidă („în picaj”) durează cât una mică și normală.
            up = rep.peak - rep.start
            speed = rule.get("stat") == "speed"
            value = (rep.amplitude / up if up > 0 else np.inf) if speed else up
            self.trace.setdefault(rule["id"], []).append((rep.end, value))
            if "threshold" not in rule:
                return []
            wrong = value > rule["threshold"] if speed else value < rule["threshold"]
        elif kind == "fatigue":
            # Abia după after_reps repetări, față de media lor: oboseala e o scădere după o serie bună, nu un început slab.
            first = rule.get("after_reps", 3)
            wrong = len(self._amplitudes) > first and rep.amplitude < rule["threshold"] * float(np.mean(self._amplitudes[:first]))
        else:
            return []
        recent = self._recent[rule["id"]]
        recent.append(wrong)
        if rule["id"] in self._given_up:
            return []
        waited = self._waiting.get(rule["id"])
        if waited is not None:  # mesajul a fost spus: persoana are give_up_after repetări să corecteze
            if wrong:
                self._waiting[rule["id"]] = waited + 1
                if waited + 1 >= rule["give_up_after"]:
                    del self._waiting[rule["id"]]
                    reminded = self._reminded.get(rule["id"], 0)
                    if reminded < rule.get("reminders", 0):  # încă o amintire, apoi încă give_up_after repetări
                        self._reminded[rule["id"]] = reminded + 1
                        return [rule]
                    self._given_up.add(rule["id"])  # atâta poate: nu i se mai spune
                return []
            del self._waiting[rule["id"]]
        if wrong:
            # Ritmul și oboseala sunt tipare: se văd abia din 2 repetări din 3 (o repetare falsă de câteva cadre nu e
            # grabă, una mai mică nu e oboseală). Corecturile de poziție sună după rep_needed repetări greșite.
            # O regulă își poate pune propriul rep_needed (ex. adâncimea, unde o repetare mică e adesea începutul sau finalul).
            needed = 2 if kind in PATTERN_KINDS else rule.get("rep_needed", self.settings.get("rep_needed", 2))
            if rule["id"] in self._silenced or sum(recent) < needed:
                return []  # once: spusă o dată, nu se repetă cât timp persoana nu se corectează
            if rule["id"] in self._fixed and rule.get("relapse"):
                # S-a corectat, apoi a revenit: nu repetăm corectura, spunem mesajul regulii relapse (oboseala).
                other = next((r for r in self.rules if r["id"] == rule["relapse"]), None)
                if other is not None:
                    if other.get("once") and other["id"] in self._silenced:
                        # Oboseala s-a spus deja o dată: nu o repetăm; regula așteaptă în tăcere corectarea.
                        self._fixed.discard(rule["id"])
                        self._silenced.add(rule["id"])
                        self._corrected.add(rule["id"])
                        return []
                    return [{**other, "priority": rule["priority"], "after": rule["id"]}]
            return [rule]
        if rule["id"] in self._corrected and not any(list(recent)[-2:]) and len(recent) >= 2:
            self._corrected.discard(rule["id"])
            self._silenced.discard(rule["id"])
            if rule.get("relapse"):
                self._fixed.add(rule["id"])
            self._spoken_at.pop(rule["message"], None)  # dacă greșeala revine, se spune imediat, nu după repeat_s
            return [{"id": "good_job", "priority": 4, "message": GOOD_JOB}]
        return []

    def _choose(self, t, alerts):
        if not alerts or t - self._last_message_t < self.settings["gap_s"]:
            return None
        fresh = [a for a in alerts if t - self._spoken_at.get(a["message"], -np.inf) >= self.settings["repeat_s"]]
        if not fresh:
            return None
        rule = min(fresh, key=lambda a: a["priority"])
        self._spoken_at[rule["message"]] = t
        self._last_message_t = t
        if rule["id"] != "good_job":
            self.counts[rule["id"]] = self.counts.get(rule["id"], 0) + 1
            if rule.get("kind") == "rep":
                self._corrected.add(rule["id"])
            if rule.get("give_up_after"):
                self._waiting[rule["id"]] = 0
            if rule.get("once"):
                self._silenced.add(rule["id"])
            if "after" in rule:  # oboseala spusă în locul unei corecturi: regula aceea așteaptă din nou corectarea
                self._fixed.discard(rule["after"])
                self._silenced.add(rule["after"])
                self._corrected.add(rule["after"])
        return rule["message"]

    def summary(self):
        """{mesaj: de câte ori a fost spus}, pentru rezultatul sesiunii („Ce poți îmbunătăți”).

        Fără regulile din SUMMARY_SKIP: „Dacă obosești, ia o pauză.” e un sfat spus live, nu ceva de îmbunătățit."""
        rules = {r["id"]: r for r in self.rules}
        return {rules[k]["message"]: v for k, v in sorted(self.counts.items(), key=lambda kv: -kv[1])
                if rules[k]["kind"] not in SUMMARY_SKIP}
