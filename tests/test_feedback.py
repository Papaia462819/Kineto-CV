import json

import numpy as np
import pytest

from src.feedback import GOOD_JOB, RULES_FILE, FeedbackEngine, RepTimes, general_rules, load_rules

SETTINGS = {"hold_s": 0.7, "repeat_s": 6.0, "gap_s": 3.0}
ARMS = {"id": "arms_higher", "kind": "rep", "measure": "shoulder", "stat": "peak", "bad": "low", "threshold": 145,
        "priority": 3, "message": "Ridică brațele mai sus."}
HIPS = {"id": "hips_still", "kind": "hold", "measure": "pelvis_shift", "relative": True, "threshold": 10,
        "priority": 1, "message": "Ține șoldurile nemișcate."}
TILT = {"id": "tilt_more", "kind": "rep", "measure": "tilt", "stat": "both_sides", "relative": True, "bad": "low",
        "threshold": 10, "priority": 3, "message": "Înclină-te mai mult."}


def measures(**values):
    base = {"shoulder": 20.0, "pelvis_shift": 0.0, "tilt": 0.0}
    return {**base, **values}


def run_reps(engine, peaks, start_t=0.0, period=3.0, measure="shoulder", low=20.0):
    """O repetare pe perioadă: urcă până la vârf și coboară; întoarce mesajele spuse (timp, mesaj)."""
    said = []
    t = start_t
    for peak in peaks:
        for k in range(int(period * 30)):
            phase = k / (period * 30)
            value = low + (peak - low) * np.sin(np.pi * phase)
            rep = RepTimes(t - period + 1 / 30, t - period / 2, t, peak - low) if k == 0 and t > start_t else None
            message = engine.update(t, measures(**{measure: value}), rep)
            if message:
                said.append((round(t, 1), message))
            t += 1 / 30
    return said, t


def test_rep_rule_needs_two_of_three_and_praises_the_fix():
    engine = FeedbackEngine([ARMS], SETTINGS)
    said, _ = run_reps(engine, [160, 120, 160, 120, 120, 160, 160, 160])
    messages = [m for _, m in said]
    assert messages.count("Ridică brațele mai sus.") == 1  # o greșeală izolată nu sună; două din trei da
    assert messages[-1] == GOOD_JOB
    assert engine.summary() == {"Ridică brațele mai sus.": 1}


def test_fatigue_advice_is_spoken_but_not_listed_as_something_to_improve():
    tired = {"id": "tired", "kind": "fatigue", "threshold": 0.6, "priority": 3, "message": "Dacă obosești, ia o pauză."}
    engine = FeedbackEngine([tired], SETTINGS)
    said, _ = run_reps(engine, [160] * 4 + [60] * 4)  # amplitudinea scade de la 140° la 40°
    assert "Dacă obosești, ia o pauză." in [m for _, m in said]
    assert engine.summary() == {}


def test_correction_after_the_first_wrong_rep_when_rep_needed_is_one():
    peaks = [160, 120, 160, 160]  # a doua repetare e prea joasă, apoi revine
    assert run_reps(FeedbackEngine([ARMS], SETTINGS), peaks)[0] == []  # implicit: 2 din 3
    said, _ = run_reps(FeedbackEngine([ARMS], {**SETTINGS, "rep_needed": 1}), peaks)
    assert said == [(6.0, ARMS["message"])]  # imediat după repetarea greșită
    said, _ = run_reps(FeedbackEngine([{**ARMS, "rep_needed": 2}], {**SETTINGS, "rep_needed": 1}), peaks)
    assert said == []  # regula își poate cere propriul număr


DEEPER = {"id": "squat_deeper", "kind": "rep", "measure": "knee", "stat": "peak", "bad": "low", "threshold": 45,
          "give_up_after": 3, "priority": 3, "message": "Încearcă să cobori mai jos, dacă poți."}


def test_rule_with_give_up_is_said_once_when_the_person_cannot_do_more():
    engine = FeedbackEngine([DEEPER], SETTINGS)
    said, _ = run_reps(engine, [35] * 12, measure="knee", low=0.0)  # coboară mereu doar până la 35°
    assert [m for _, m in said] == [DEEPER["message"]]  # fără give_up_after s-ar repeta la fiecare 6 s
    assert engine.summary() == {DEEPER["message"]: 1}


def test_rule_with_give_up_praises_the_fix_and_can_be_said_again_later():
    engine = FeedbackEngine([DEEPER], SETTINGS)
    said, _ = run_reps(engine, [35, 35, 60, 60, 60] + [35] * 7, measure="knee", low=0.0)
    assert [m for _, m in said] == [DEEPER["message"], GOOD_JOB, DEEPER["message"]]


SWAY = {"id": "shoulders_sway", "kind": "rep", "measure": "shoulder_x", "over": "pelvis_x", "stat": "range_ratio",
        "bad": "high", "threshold": 0.8, "priority": 1, "message": "Nu te legăna din umeri, mișcă doar bazinul."}


def run_sway(engine, shoulder_cm, pelvis_cm, reps=6, period=3.0):
    """Bazinul și umerii merg stânga-dreapta o dată pe repetare, cu amplitudinile date (cm)."""
    said, t = [], 0.0
    for _ in range(reps):
        for k in range(int(period * 30)):
            phase = np.sin(2 * np.pi * k / (period * 30))
            rep = RepTimes(t - period + 1 / 30, t - period / 2, t, 10.0) if k == 0 and t > 0 else None
            message = engine.update(t, measures(shoulder_x=50 + shoulder_cm * phase, pelvis_x=50 + pelvis_cm * phase), rep)
            if message:
                said.append(message)
            t += 1 / 30
    return said


def test_range_ratio_catches_shoulders_moving_more_than_the_pelvis():
    assert run_sway(FeedbackEngine([SWAY], SETTINGS), shoulder_cm=3, pelvis_cm=8) == []  # corect: umerii abia se mișcă
    assert SWAY["message"] in run_sway(FeedbackEngine([SWAY], SETTINGS), shoulder_cm=15, pelvis_cm=4)  # legănat
    assert SWAY["message"] in run_sway(FeedbackEngine([SWAY], SETTINGS), shoulder_cm=10, pelvis_cm=0)  # doar umerii


def test_reminder_once_more_after_three_failed_reps_then_silence():
    said, _ = run_reps(FeedbackEngine([{**DEEPER, "reminders": 1}], SETTINGS), [35] * 12, measure="knee", low=0.0)
    assert said == [(6.0, DEEPER["message"]), (15.0, DEEPER["message"])]  # după a 2-a repetare, apoi după încă 3


def test_after_a_fix_the_relapse_is_said_at_once():
    settings = {**SETTINGS, "repeat_s": 20.0, "gap_s": 2.5, "rep_needed": 1}  # fără regula nouă, a doua oară ar aștepta 20 s
    said, _ = run_reps(FeedbackEngine([ARMS], settings), [120, 160, 160, 120, 160])
    assert said == [(3.0, ARMS["message"]), (9.0, GOOD_JOB), (12.0, ARMS["message"])]


def test_too_fast_by_speed_catches_a_deep_drop_not_a_slow_deep_squat():
    rule = {"id": "too_fast", "kind": "too_fast", "stat": "speed", "threshold": 150, "priority": 2, "message": "incet"}
    def said(reps):  # (amplitudine, durata coborârii)
        engine, t, out = FeedbackEngine([dict(rule)], SETTINGS), 0.0, []
        for amplitude, down in reps:
            t += 3.0
            message = engine.update(t, measures(), RepTimes(t - 2.5, t - 2.5 + down, t, amplitude))
            out += [message] if message else []
        return out
    assert "incet" in said([(120, 0.5)] * 4)  # 240°/s: în picaj
    assert said([(120, 1.0)] * 4) == []  # la fel de adânc, controlat
    assert said([(50, 0.5)] * 4) == []  # 100°/s: scurtă, dar mică


def test_fatigue_only_after_a_good_series():
    tired = {"id": "tired", "kind": "fatigue", "threshold": 0.6, "after_reps": 7, "priority": 3, "message": "pauza"}
    assert "pauza" in [m for _, m in run_reps(FeedbackEngine([dict(tired)], SETTINGS), [160] * 7 + [60] * 4)[0]]
    assert run_reps(FeedbackEngine([dict(tired)], SETTINGS), [160] * 4 + [60] * 5)[0] == []  # scade prea devreme
    early = {**tired, "after_reps": 3}  # cum era: față de primele 3
    assert "pauza" in [m for _, m in run_reps(FeedbackEngine([early], SETTINGS), [160] * 4 + [60] * 5)[0]]


def test_median_stat_ignores_a_short_dip():
    rule = {"id": "arms", "kind": "rep", "measure": "shoulder", "stat": "median", "bad": "low", "threshold": 100,
            "priority": 2, "message": "jos"}
    engine = FeedbackEngine([dict(rule)], {**SETTINGS, "rep_needed": 1})
    said, _ = run_reps(engine, [160, 160, 160], low=20.0)  # urcă și coboară: mediana e la mijloc, peste 100
    assert said == [] and all(v > 100 for _, v in engine.trace["arms"])
    min_rule = {**rule, "id": "arms_min", "stat": "min"}  # cel mai jos punct e jos la fiecare repetare
    assert run_reps(FeedbackEngine([min_rule], {**SETTINGS, "rep_needed": 1}), [160, 160, 160], low=20.0)[0] != []


def test_general_rule_can_skip_an_exercise():
    config = {"settings": SETTINGS, "exercises": {"1": [], "4": []},
              "general": [{"id": "tired", "kind": "fatigue", "except": [4], "threshold": 0.6, "priority": 3, "message": "p"}]}
    assert [r["id"] for r in general_rules(config, 1)] == ["tired"]
    assert general_rules(config, 4) == []
    assert all(r["id"] != "tired" for r in load_rules(4)[1])  # configurația reală: fără oboseală la rotația bazinului


TIRED = {"id": "tired", "kind": "fatigue", "threshold": 0.6, "after_reps": 100, "priority": 3, "message": "Dacă obosești, ia o pauză."}


def test_once_is_not_repeated_until_fixed_then_praise_then_fatigue_on_relapse():
    deeper = {**DEEPER, "once": True, "relapse": "tired"}
    deeper.pop("give_up_after")
    peaks = [35, 35, 35, 35, 60, 60, 35, 35, 35, 60, 60, 60]  # mică ×4, corectat, revine mică ×3, corectat
    said, _ = run_reps(FeedbackEngine([deeper, dict(TIRED)], SETTINGS), peaks, measure="knee", low=0.0)
    assert said == [(6.0, DEEPER["message"]), (18.0, GOOD_JOB), (24.0, TIRED["message"]), (33.0, GOOD_JOB)]
    never_fixed, _ = run_reps(FeedbackEngine([dict(deeper), dict(TIRED)], SETTINGS), [35] * 12, measure="knee", low=0.0)
    assert never_fixed == [(6.0, DEEPER["message"])]  # nu se repetă dacă nu se corectează


def test_fatigue_is_said_once_even_after_several_relapses():
    deeper = {**DEEPER, "once": True, "relapse": "tired"}
    deeper.pop("give_up_after")
    tired = {**TIRED, "once": True}
    peaks = [35, 35, 60, 60, 35, 35, 60, 60, 35, 35, 60, 60]  # corectat și revenit de două ori
    said, _ = run_reps(FeedbackEngine([deeper, tired], SETTINGS), peaks, measure="knee", low=0.0)
    assert said == [(6.0, DEEPER["message"]), (12.0, GOOD_JOB), (18.0, TIRED["message"]), (24.0, GOOD_JOB)]


def test_hold_rule_needs_the_deviation_to_last():
    engine = FeedbackEngine([HIPS], SETTINGS)
    engine.set_baseline([measures(pelvis_shift=5.0)] * 10)  # bazinul stă natural deplasat: acesta e „normalul”
    said = []
    for k in range(300):
        t = k / 30
        shift = 5.0 + (15.0 if 1.0 <= t < 1.4 or t >= 5.0 else 0.0)  # 0,4 s scurt, apoi lung
        message = engine.update(t, measures(pelvis_shift=shift))
        if message:
            said.append((round(t, 2), message))
    assert said == [(5.7, "Ține șoldurile nemișcate.")]


def test_rejected_frames_do_not_trigger_hold_rules():
    engine = FeedbackEngine([HIPS], SETTINGS)
    engine.set_baseline([measures()] * 10)
    assert all(engine.update(k / 30, None) is None for k in range(90))


def test_side_rules_skip_the_first_rep_and_measure_both_sides():
    engine = FeedbackEngine([TILT], SETTINGS)
    engine.set_baseline([measures()] * 10)
    said, t = [], 0.0
    # Înclinări: spre dreapta doar -4°, apoi spre stânga +20°; repetarea se anunță la revenire.
    for cycle in range(6):
        cycle_start = t
        for target in (-4.0, 20.0):
            for _ in range(30):
                engine.update(t, measures(tilt=target))
                t += 1 / 30
        rep = RepTimes(cycle_start + 0.5, cycle_start + 1.5, t, 24.0)
        message = engine.update(t, measures(tilt=-4.0), rep)
        if message:
            said.append(message)
        t += 1 / 30
    assert said and said[0] == "Înclină-te mai mult."
    assert len(engine.trace["tilt_more"]) == 5  # prima repetare nu se măsoară
    assert all(v == pytest.approx(4.0) for _, v in engine.trace["tilt_more"])  # partea mai slabă


def test_one_message_at_a_time_most_important_first():
    engine = FeedbackEngine([ARMS, HIPS], SETTINGS)
    engine.set_baseline([measures()] * 10)
    said = []
    for k in range(600):
        t = k / 30
        rep = RepTimes(t - 2, t - 1, t, 20) if k % 90 == 89 else None
        message = engine.update(t, measures(shoulder=100.0, pelvis_shift=20.0), rep)
        if message:
            said.append((round(t, 1), message))
    assert said[0][1] == "Ține șoldurile nemișcate."  # stabilitatea are prioritate
    gaps = np.diff([t for t, _ in said])
    assert (gaps >= SETTINGS["gap_s"] - 1e-9).all()


def test_calibrated_rules_file_is_complete():
    config = json.loads(RULES_FILE.read_text(encoding="utf-8"))
    for exercise in range(1, 6):
        settings, rules = load_rules(exercise)
        enabled = [r for r in rules if r.get("enabled", True)]
        assert enabled, f"Es{exercise} fără reguli"
        for rule in enabled:
            assert rule["message"]
            if rule["kind"] in ("rep", "hold", "too_fast", "idle", "fatigue"):
                assert np.isfinite(rule["threshold"])
    assert config["settings"]["hold_s"] > 0
