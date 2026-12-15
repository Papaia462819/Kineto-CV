import numpy as np
import pandas as pd
import pytest

from src.clinical_features import clinical_feature_names, clinical_summary
from src.execution_features import ANGLES, REPETITION_DETAILS, REPETITION_NAMES, repetition_details, repetition_summary

FPS = 30.0


def angles_with_reps(amplitudes, period_s=3.0, rest_s=1.0):
    """Unghiul umerilor urcă și coboară o dată pe repetare, cu pauză între repetări."""
    pieces = [np.zeros(int(rest_s * FPS))]
    for amplitude in amplitudes:
        t = np.arange(int(period_s * FPS))
        pieces += [amplitude * np.sin(np.pi * t / len(t)), np.zeros(int(rest_s * FPS))]
    curve = 20 + np.concatenate(pieces)
    table = pd.DataFrame({a: np.full(len(curve), 10.0) for a in ANGLES})
    table["shoulder_L"] = table["shoulder_R"] = curve
    table["shoulder_mean"] = curve
    table["knee_flexion_mean"] = 0.0
    return table


def test_repetition_summary_counts_and_measures_reps():
    row = repetition_summary(angles_with_reps([100] * 5), exercise=1, fps=FPS)
    assert set(row) == set(REPETITION_NAMES)
    assert row["rep__count"] == 5
    assert row["rep__rom_mean"] == pytest.approx(100, rel=0.05)
    assert row["rep__rom_cv"] == pytest.approx(0, abs=0.02)
    assert row["rep__interval_cv"] == pytest.approx(0, abs=0.02)
    assert row["rep__asymmetry"] == pytest.approx(0, abs=1e-6)


def test_repetition_details_has_one_row_per_rep_matching_the_summary():
    angles = angles_with_reps([120, 120, 100, 80, 60, 60])
    details = repetition_details(angles, exercise=1, fps=FPS)
    summary = repetition_summary(angles, exercise=1, fps=FPS)
    assert len(details) == summary["rep__count"] == 6
    assert all(list(d) == REPETITION_DETAILS for d in details)
    rom = [d["rom"] for d in details]
    assert rom == pytest.approx([120, 120, 100, 80, 60, 60], rel=0.05)
    assert np.mean(rom) == pytest.approx(summary["rep__rom_mean"], abs=0.01)
    assert all(d["up_s"] > 0 and d["down_s"] > 0 for d in details)


def test_repetition_details_without_reps_or_symmetry():
    assert repetition_details(angles_with_reps([]), exercise=1, fps=FPS) == []
    table = angles_with_reps([100] * 3)
    table["trunk_tilt"] = table["shoulder_mean"]  # exercițiul 2 nu are pereche stânga/dreapta
    details = repetition_details(table, exercise=2, fps=FPS)
    assert len(details) == 3 and all(d["asymmetry"] is None for d in details)


def test_exercise_4_chart_shows_shoulder_movement_but_model_keeps_its_column():
    table = angles_with_reps([12] * 4)
    table["trunk_tilt"] = table["shoulder_mean"]  # repetările exercițiului 4 se numără din trunk_tilt
    table["shoulder_rotation"] = 0.0  # umerii stau pe loc...
    table["trunk_rotation"] = table["shoulder_mean"]  # ...iar umerii față de bazin se schimbă cu rotația bazinului
    details = repetition_details(table, exercise=4, fps=FPS)
    summary = repetition_summary(table, exercise=4, fps=FPS)
    assert len(details) == 4 and all(d["compensation"] == 0 for d in details)  # graficul: nicio compensare
    assert summary["rep__compensation"] > 5  # modelul: aceeași coloană ca la antrenare


def test_exercise_3_chart_has_no_compensation_but_model_keeps_its_column():
    table = angles_with_reps([60] * 4)
    table["shoulder_rotation"] = table["shoulder_mean"]  # repetările exercițiului 3 se numără din rotația umerilor
    table["pelvis_rotation"] = 0.5 * table["shoulder_mean"]  # bazinul se rotește odată cu umerii, ca pe cameră
    details = repetition_details(table, exercise=3, fps=FPS)
    summary = repetition_summary(table, exercise=3, fps=FPS)
    assert len(details) == 4 and all(d["compensation"] is None for d in details)  # graficul: lipsește
    assert summary["rep__compensation"] > 10  # modelul: aceeași coloană ca la antrenare


def test_exercise_5_chart_shows_forward_lean_and_which_leg_but_no_knee_difference():
    table = angles_with_reps([100] * 4)
    table["knee_flexion_mean"] = table["shoulder_mean"]  # repetările exercițiului 5 se numără din genunchi
    table["knee_flexion_L"], table["knee_flexion_R"] = table["shoulder_mean"], 0.8 * table["shoulder_mean"]
    table["trunk_lean"] = 0.3 * table["shoulder_mean"]  # trunchiul se apleacă în față...
    depth = (table["shoulder_mean"] - 20) / 100  # 0 în picioare, 1 jos
    table["trunk_tilt"] = 3.0 - 20 * depth  # ...și jos se înclină 20° spre dreapta (stă puțin strâmb și în picioare)
    table.loc[: len(table) // 2, "trunk_tilt"] = 3.0 + 12 * depth  # primele repetări: 12° spre stânga
    details = repetition_details(table, exercise=5, fps=FPS)
    summary = repetition_summary(table, exercise=5, fps=FPS)
    assert len(details) == 4
    assert all(d["compensation"] > 10 and d["asymmetry"] is None for d in details)  # graficul: aplecarea, fără genunchi
    assert [d["side_lean"] for d in details] == pytest.approx([12, 12, -20, -20], rel=0.15)  # + stânga, − dreapta
    assert summary["rep__compensation"] > 10 and summary["rep__asymmetry"] > 10  # modelul: coloanele de la antrenare
    pelvis = angles_with_reps([12] * 3)
    pelvis["trunk_tilt"] = pelvis["shoulder_mean"]  # exercițiul 4 numără din trunk_tilt și n-are grafic stânga–dreapta
    assert all(d["side_lean"] is None for d in repetition_details(pelvis, exercise=4, fps=FPS))


def test_exercise_1_chart_shows_which_arm_went_higher():
    table = angles_with_reps([100] * 3)
    table["shoulder_R"] = 20 + 0.8 * (table["shoulder_mean"] - 20)  # brațul drept urcă doar 80°
    details = repetition_details(table, exercise=1, fps=FPS)
    assert [d["side_lean"] for d in details] == pytest.approx([20, 20, 20], rel=0.1)  # stângul, cu ~20° mai mult
    assert all(d["asymmetry"] is None for d in details)  # graficul fără semn nu se mai arată
    assert repetition_summary(table, exercise=1, fps=FPS)["rep__asymmetry"] == pytest.approx(20, rel=0.1)  # modelul


def test_exercise_2_chart_shows_how_far_you_tilted_to_each_side():
    table = angles_with_reps([1] * 4, period_s=3.0)
    t = np.arange(len(table)) / FPS
    phase = np.sin(2 * np.pi * (t - 1.0) / 3.0) * (t >= 1.0)  # stânga, apoi dreapta, după o secundă în picioare
    left = np.where(t < 7.0, 20.0, 12.0)  # primele repetări: 20° stânga, 12° dreapta; apoi la fel
    table["trunk_tilt"] = 2.0 + np.where(phase > 0, left, 12.0) * phase  # stă puțin strâmb și în picioare (2°)
    details = repetition_details(table, exercise=2, fps=FPS)
    assert len(details) >= 3
    assert details[0]["reach_left"] == pytest.approx(20, abs=1.5) and details[0]["reach_right"] == pytest.approx(12, abs=1.5)
    assert details[-1]["reach_left"] == pytest.approx(12, abs=1.5) and details[-1]["reach_right"] == pytest.approx(12, abs=1.5)
    assert all(d["side_lean"] is None for d in details)  # graficul cu o bară nu mai e la exercițiul 2


def test_exercise_3_chart_shows_arm_height_and_turn_to_each_side():
    table = angles_with_reps([1] * 4, period_s=3.0)
    t = np.arange(len(table)) / FPS
    phase = np.sin(2 * np.pi * (t - 1.0) / 3.0) * (t >= 1.0)  # o secundă de start, apoi stânga–dreapta
    table["shoulder_rotation"] = 5.0 + np.where(phase > 0, 60.0, 40.0) * phase  # 60° spre stânga, 40° spre dreapta
    table["wrist_height"] = -10.0 - 2.0 * t  # mâinile coboară încet
    details = repetition_details(table, exercise=3, fps=FPS)
    assert len(details) >= 3
    assert details[0]["reach_left"] == pytest.approx(60, abs=2) and details[0]["reach_right"] == pytest.approx(40, abs=2)
    heights = [d["arm_height"] for d in details]
    assert heights == sorted(heights, reverse=True) and heights[-1] < -20  # au căzut în timp
    assert all(d["compensation"] is None and d["side_lean"] is None for d in details)
    assert all(d["arm_height"] is None for d in repetition_details(angles_with_reps([100] * 3), exercise=1, fps=FPS))


def test_fatigue_sees_shrinking_amplitude():
    row = repetition_summary(angles_with_reps([120, 120, 100, 80, 60, 60]), exercise=1, fps=FPS)
    assert row["rep__count"] == 6
    assert row["rep__rom_fatigue"] == pytest.approx(0.5, rel=0.05)
    assert row["rep__rom_cv"] > 0.2


def test_no_reps_gives_zero_count_and_nan():
    row = repetition_summary(angles_with_reps([]), exercise=1, fps=FPS)
    assert row["rep__count"] == 0
    assert np.isnan(row["rep__rom_mean"])


def standing_joints(frames=300):
    base = {"shoulder_L": (0.2, 1.4, 2.0), "shoulder_R": (-0.2, 1.4, 2.0), "elbow_L": (0.2, 1.1, 2.0),
            "elbow_R": (-0.2, 1.1, 2.0), "wrist_L": (0.2, 0.8, 2.0), "wrist_R": (-0.2, 0.8, 2.0),
            "hip_L": (0.1, 0.9, 2.0), "hip_R": (-0.1, 0.9, 2.0), "knee_L": (0.1, 0.5, 2.0),
            "knee_R": (-0.1, 0.5, 2.0), "ankle_L": (0.1, 0.1, 2.0), "ankle_R": (-0.1, 0.1, 2.0)}
    return {name: np.tile(np.array(xyz, dtype=float), (frames, 1)) for name, xyz in base.items()}


@pytest.mark.parametrize("exercise", [1, 2, 3, 4, 5])
def test_clinical_summary_matches_names(exercise):
    row = clinical_summary(standing_joints(), exercise, FPS)
    assert list(row) == clinical_feature_names(exercise)


def test_forward_arm_raise_angle_and_peaks():
    """Es1: brațele întinse urcă în față de la 0° la 90° de 5 ori; unghiul MATLAB din plan sagital urmărește asta."""
    joints = standing_joints(frames=5 * 90 + 30)
    t = np.arange(len(joints["elbow_L"]))
    lift = np.radians(90) * np.clip(np.sin(np.pi * (t - 15) / 90), 0, None) * ((t >= 15) & (t < 15 + 5 * 90))
    for side in "LR":
        shoulder = joints[f"shoulder_{side}"]
        for joint, length in (("elbow", 0.3), ("wrist", 0.6)):
            joints[f"{joint}_{side}"] = shoulder + length * np.c_[0 * t, -np.cos(lift), -np.sin(lift)]
    row = clinical_summary(joints, 1, FPS)
    assert row["clin__shoulder_ext_L__peak_mean"] == pytest.approx(90, abs=2)
    assert row["clin__shoulder_ext_L__valley_mean"] == pytest.approx(0, abs=2)
    assert row["clin__shoulder_ext_L__interval_cv"] == pytest.approx(0, abs=0.02)
    assert row["clin__elbow_L__mean"] == pytest.approx(180, abs=1e-6)
    assert row["clin__hand_distance__mean"] == pytest.approx(0.4 / 0.5)  # 40 cm între mâini / trunchi de 50 cm


def test_distances_do_not_depend_on_body_size():
    small, big = standing_joints(), {k: 1.3 * v for k, v in standing_joints().items()}
    a, b = clinical_summary(small, 1, FPS), clinical_summary(big, 1, FPS)
    for name in ("clin__trunk_area__mean", "clin__hand_distance__mean", "clin__ankle_distance__mean"):
        assert a[name] == pytest.approx(b[name])


def test_missing_frames_do_not_crash():
    joints = standing_joints()
    for value in joints.values():
        value[50:120] = np.nan
    row = clinical_summary(joints, 4, FPS)
    assert row["clin__shoulder_width__mean"] == pytest.approx(0.4 / 0.5)


def test_clinical_score_model_learns_and_stays_in_range():
    from src.clinical_features import clinical_feature_names
    from src.clinical_score import ClinicalScoreModel
    from src.execution_features import FEATURE_NAMES

    rng = np.random.default_rng(0)
    rows = []
    for exercise in range(1, 6):
        names = FEATURE_NAMES + REPETITION_NAMES + clinical_feature_names(exercise)
        for i in range(40):
            quality = rng.uniform(0, 1)
            row = {name: rng.normal() for name in names}
            row["shoulder_L__range"] = 100 * quality + rng.normal(0, 5)  # mișcarea mai amplă → scor mai mare
            rows.append({**row, "exercise": exercise, "score_total": 10 + 40 * quality})
    table = pd.DataFrame(rows)
    train, test = table.iloc[::2].reset_index(drop=True), table.iloc[1::2].reset_index(drop=True)
    prediction = ClinicalScoreModel().fit(train).predict(test)
    assert prediction.min() >= 0 and prediction.max() <= 50
    assert np.corrcoef(prediction, test["score_total"])[0, 1] > 0.8
