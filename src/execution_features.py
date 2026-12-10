"""Transformă o execuție întreagă într-un rând de numere, pentru modelele învățate (E7, E8).

Rândul nu depinde de exercițiu: aceleași unghiuri și statistici pentru toate execuțiile,
altfel clasificatorul ar primi răspunsul ascuns în date.
"""
import warnings

import numpy as np

from src.features import (ARM_HEIGHT, DISPLAY_COMPENSATION_ANGLE, DISPLAY_SYMMETRY, PRIMARY_ANGLE, REP_PROMINENCE, SIDE_LEAN, TURN_SIDES,
                          SYMMETRY_PAIR, compute_angles, named_joints, repetition_table)
from src.filters import smooth_keypoints
from src.quality import OK, clean_sequence
from src.reps import find_reps, valleys

ANGLES = [
    "shoulder_L", "shoulder_R", "elbow_L", "elbow_R", "knee_flexion_L", "knee_flexion_R",
    "hip_flexion_L", "hip_flexion_R", "trunk_tilt", "trunk_lean", "trunk_rotation", "pelvis_rotation",
    "shoulder_rotation",
]
STATISTICS = ["mean", "std", "p5", "p95", "range", "speed"]
FEATURE_NAMES = [f"{angle}__{stat}" for angle in ANGLES for stat in STATISTICS]


def joints_from_mediapipe(image_kp, world_kp, fps=30.0, mirrored=False):
    """Verificare, netezire, axe comune. Întoarce ({articulație: cadre × 3}, partea de cadre păstrate)."""
    _, world, status, _ = clean_sequence(image_kp, world_kp, fps, mirrored=mirrored)
    joints = named_joints(smooth_keypoints(world), "mediapipe", mirrored)
    return joints, float(np.mean(status == OK)) if len(status) else 0.0


def joints_from_kinect(points):
    """Kinect nu trece prin verificare (are adâncime măsurată și nu răstoarnă scheletul), doar prin netezire."""
    present = ~np.isnan(points[:, :, 0]).any(axis=1)
    return named_joints(smooth_keypoints(points), "kinect"), float(np.mean(present)) if len(points) else 0.0


def angles_from_mediapipe(image_kp, world_kp, fps=30.0, mirrored=False):
    """Verificare, netezire, unghiuri. Întoarce (unghiuri, partea de cadre păstrate)."""
    joints, kept = joints_from_mediapipe(image_kp, world_kp, fps, mirrored)
    return compute_angles(joints), kept


def angles_from_kinect(points):
    joints, kept = joints_from_kinect(points)
    return compute_angles(joints), kept


def summarize(angles, fps=30.0):
    """78 de numere: 6 statistici pentru fiecare din cele 13 unghiuri, pe cadrele măsurate."""
    row = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for angle in ANGLES:
            values = angles[angle].to_numpy(dtype=float)
            valid = values[~np.isnan(values)]
            if len(valid) < 2:
                row.update({f"{angle}__{stat}": np.nan for stat in STATISTICS})
                continue
            p5, p95 = np.percentile(valid, [5, 95])
            row[f"{angle}__mean"] = valid.mean()
            row[f"{angle}__std"] = valid.std()
            row[f"{angle}__p5"] = p5
            row[f"{angle}__p95"] = p95
            row[f"{angle}__range"] = p95 - p5
            # Viteza doar între cadre vecine măsurate: un gol nu devine o mișcare bruscă.
            row[f"{angle}__speed"] = np.nanmean(np.abs(np.diff(values))) * fps
    return row


def valid_seconds(angles, fps=30.0):
    return float(angles[ANGLES].notna().all(axis=1).sum() / fps)


# Grupul B: măsurători pe repetări. Aici exercițiul e cunoscut, deci știm ce unghi urmărim.
REPETITION_NAMES = [
    "rep__count", "rep__rom_mean", "rep__rom_cv", "rep__rom_fatigue", "rep__peak_mean", "rep__valley_mean",
    "rep__up_s", "rep__down_s", "rep__duration_cv", "rep__interval_cv", "rep__jerk", "rep__compensation",
    "rep__asymmetry",
]


def _cv(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 2 or values.mean() == 0:
        return np.nan
    return float(values.std() / abs(values.mean()))


def _find_reps(angles, exercise, fps):
    """Unghiul principal și repetările lui: aceleași pentru rezumat și pentru măsurile pe repetare."""
    primary = angles[PRIMARY_ANGLE[exercise]].to_numpy(dtype=float)
    return primary, find_reps(primary, fps, prominence=REP_PROMINENCE[exercise])


def repetition_summary(angles, exercise, fps=30.0):
    """Rezumă repetările unei execuții: cât de mult, cât de constant, în ce ritm, cu ce compensări."""
    row = dict.fromkeys(REPETITION_NAMES, np.nan)
    primary, reps = _find_reps(angles, exercise, fps)
    row["rep__count"] = len(reps)
    if not reps:
        return row
    table = repetition_table(angles, reps, exercise, fps)
    rom = np.array([r.amplitude for r in reps])  # vârf minus vale; fereastra repetării e tăiată la 10% deasupra văii
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row["rep__rom_mean"] = float(np.nanmean(rom))
        row["rep__rom_cv"] = _cv(rom)
        # Oboseala: amplitudinea ultimelor repetări față de primele.
        if len(rom) >= 3:
            third = max(1, len(rom) // 3)
            row["rep__rom_fatigue"] = float(np.nanmean(rom[-third:]) / np.nanmean(rom[:third]))
        row["rep__peak_mean"] = float(np.nanmean([primary[r.peak] for r in reps]))
        row["rep__valley_mean"] = float(np.nanmean(valleys(primary, reps)))
        row["rep__up_s"] = float(table["up_s"].mean())
        row["rep__down_s"] = float(table["down_s"].mean())
        row["rep__duration_cv"] = _cv(table["up_s"] + table["down_s"])
        row["rep__interval_cv"] = _cv(np.diff([r.peak for r in reps]))
        row["rep__jerk"] = float(np.nanmedian(np.log(table["jerk"]))) if table["jerk"].notna().any() else np.nan
        row["rep__compensation"] = float(np.nanmean(table["compensation"]))
        if exercise in SYMMETRY_PAIR:
            row["rep__asymmetry"] = float(np.nanmean(table["asymmetry"]))
    return row


# Măsurile fiecărei repetări, pentru graficul din aplicație (rezumatul de mai sus păstrează doar mediile lor).
REPETITION_DETAILS = ["rom", "up_s", "down_s", "jerk", "compensation", "asymmetry", "side_lean", "arm_height",
                      "turn_left", "turn_right"]
SIDE_LEAN_WINDOW_S = 0.15  # jos și în picioare se ia media pe ±0,15 s, nu un singur cadru


def repetition_details(angles, exercise, fps=30.0):
    """Un dicționar pe repetare, în ordine: amplitudinea (grade), urcarea și coborârea (s), netezimea
    (jerk normalizat, mai mic = mai lin), compensarea, asimetria și lăsarea pe un picior (grade, cu semn).
    Repetările sunt aceleași ca în rezumat. Valorile lipsă sunt None, ca JSON-ul să rămână valid.
    Compensarea vine din DISPLAY_COMPENSATION_ANGLE (la exercițiul 4 diferă de cea din model, la 3 și 5 lipsește),
    asimetria doar la exercițiile din DISPLAY_SYMMETRY, lăsarea pe un picior doar la SIDE_LEAN; vezi src/features.py."""
    _, reps = _find_reps(angles, exercise, fps)
    if not reps:
        return []
    shown = DISPLAY_COMPENSATION_ANGLE[exercise]
    table = repetition_table(angles, reps, exercise, fps, shown)
    if shown is None:
        table["compensation"] = np.nan
    table["rom"] = [r.amplitude for r in reps]  # ca în rezumat (rep__rom_mean): vârf minus vale
    if "asymmetry" not in table or exercise not in DISPLAY_SYMMETRY:
        table["asymmetry"] = np.nan
    table["side_lean"] = _side_lean(angles, reps, exercise, fps) if exercise in SIDE_LEAN else np.nan
    # Mâinile față de umeri (cm, negativ = sub umeri): mediana din repetare, ca să se vadă dacă au căzut în timp.
    wrists = angles["wrist_height"].to_numpy(dtype=float) if "wrist_height" in angles else None
    table["arm_height"] = [np.nanmedian(wrists[r.start:r.end + 1]) for r in reps] if exercise in ARM_HEIGHT and wrists is not None else np.nan
    if exercise in TURN_SIDES:  # rotația umerilor din poziția de start: pozitiv = spre stânga persoanei
        table["turn_left"], table["turn_right"] = _two_sides(angles["shoulder_rotation"].to_numpy(dtype=float), reps)
    else:
        table["turn_left"] = table["turn_right"] = np.nan
    return [{key: round(float(value), 2) if np.isfinite(value) else None for key, value in row.items()}
            for row in table[REPETITION_DETAILS].to_dict("records")]


def _two_sides(signal, reps):
    """La mișcările stânga–dreapta: cât s-a dus semnalul din poziția de start (cadrele de dinaintea primei repetări)
    în sus și în jos, la fiecare repetare. Vârful repetării e o parte; cealaltă e cea mai joasă valoare până la vârful
    următor (pentru ultima repetare, cel mult o repetare mai încolo)."""
    before = signal[:reps[0].start]
    start = np.nanmedian(before) if np.isfinite(before).sum() >= 10 else np.nanmedian(signal)
    peaks = [r.peak for r in reps]
    up, down = [], []
    for k, r in enumerate(reps):
        step = peaks[k + 1] - r.peak if k + 1 < len(reps) else (r.peak - peaks[k - 1] if k else r.end - r.start)
        up.append(np.nanmax(signal[r.start:r.end + 1]) - start)
        down.append(start - np.nanmin(signal[r.peak:r.peak + step + 1]))
    return up, down


def _side_lean(angles, reps, exercise, fps):
    """Stânga–dreapta la fiecare repetare, în grade, pozitiv = spre stânga persoanei (vezi SIDE_LEAN în src/features.py).
    1: amplitudinea brațului stâng minus a celui drept.
    2: cât s-a înclinat spre stânga minus cât spre dreapta, față de poziția de start (cadrele de dinaintea primei repetări).
       Vârful repetării e partea stângă; partea dreaptă e înclinarea care urmează, până la vârful următor (pentru ultima
       repetare, cel mult o repetare mai încolo).
    5: înclinarea laterală a trunchiului jos (în jurul vârfului), minus cât era în picioare (în jurul celor două văi)."""
    if exercise == 1:
        left, right = (angles[name].to_numpy(dtype=float) for name in SYMMETRY_PAIR[1])
        span = lambda v, r: np.nanmax(v[r.start:r.end + 1]) - np.nanmin(v[r.start:r.end + 1])
        return [span(left, r) - span(right, r) for r in reps]
    tilt = angles["trunk_tilt"].to_numpy(dtype=float)
    if exercise == 2:
        left, right = _two_sides(tilt, reps)
        return [a - b for a, b in zip(left, right)]
    half = max(1, int(round(SIDE_LEAN_WINDOW_S * fps)))

    def around(frame):
        window = tilt[max(0, frame - half):frame + half + 1]
        return np.nanmean(window) if np.isfinite(window).any() else np.nan

    return [around(r.peak) - np.nanmean([around(r.start), around(r.end)]) for r in reps]
