package ro.kinetocv.app.pose

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Locale

/**
 * Portarea din Python, verificată pe date de referință produse de codul Python
 * (src/features.py și src/reps.py), pe schelete și curbe sintetice.
 */
class LiveAnalysisTest {
    private fun resource(name: String) = javaClass.classLoader!!.getResource(name)!!.readText()

    @Test
    fun primaryAngleMatchesPython() {
        val rows = resource("angles.csv").trim().lines()
        assertEquals(300, rows.size)
        for (row in rows) {
            val values = row.split(",")
            val exercise = values[0].toInt()
            val mirrored = values[1] == "1"
            val expected = values[2].toDouble()
            val world = FloatArray(Joints.VALUES) { values[3 + it].toFloat() }
            // Telefonul lucrează cu float (32 de biți), Python cu double: diferențe de ordinul 0,001°.
            assertEquals("Es$exercise", expected, primaryAngle(exercise, world, mirrored), 0.01)
        }
    }

    @Test
    fun frameMeasuresMatchPython() {
        val lines = resource("measures.csv").trim().lines()
        val header = lines.first().split(",")
        for (line in lines.drop(1)) {
            val values = line.split(",")
            val world = FloatArray(Joints.VALUES) { values[1 + MEASURES.size + it].toFloat() }
            val measures = frameMeasures(world, values[0] == "1")
            MEASURES.forEachIndexed { k, name ->
                assertEquals(header[1 + k], name)
                val expected = values[1 + k].toDouble()
                val actual = measures.getValue(name)
                if (expected.isNaN()) assertTrue(name, actual.isNaN())
                else assertEquals(name, expected, actual, 0.01 + 1e-4 * kotlin.math.abs(expected))
            }
        }
    }

    @Test
    fun feedbackEngineSaysWhatPythonSays() {
        val data = JSONObject(resource("feedback.json"))
        val rules = data.getJSONArray("rules").let { a -> List(a.length()) { parseRule(a.getJSONObject(it)) } }
        val engine = FeedbackEngine(rules, parseSettings(data.getJSONObject("settings")))
        fun measures(o: JSONObject) = o.keys().asSequence().associateWith { o.getDouble(it) }
        val baseline = data.getJSONArray("baseline")
        engine.setBaseline(List(baseline.length()) { measures(baseline.getJSONObject(it)) })
        val frames = data.getJSONArray("frames")
        val said = ArrayList<Pair<Int, String>>()
        for (i in 0 until frames.length()) {
            val frame = frames.getJSONObject(i)
            val m = if (frame.isNull("m")) null else measures(frame.getJSONObject("m"))
            val rep = if (frame.isNull("rep")) null else frame.getJSONArray("rep").let { RepTimes(it.getDouble(0), it.getDouble(1), it.getDouble(2), it.getDouble(3)) }
            engine.update(frame.getDouble("t"), m, rep)?.let { said.add(i to it) }
        }
        val expected = data.getJSONArray("said").let { a -> List(a.length()) { a.getJSONArray(it).let { p -> p.getInt(0) to p.getString(1) } } }
        assertEquals(expected, said)
        val summary = data.getJSONObject("summary")
        assertEquals(summary.keys().asSequence().associateWith { summary.getInt(it) }, engine.summary())
    }

    @Test
    fun fatigueAdviceIsSpokenButNotListedAsSomethingToImprove() {
        // Ca testul din tests/test_feedback.py: amplitudinea scade de la 140° la 40°.
        val tired = parseRule(JSONObject("""{"id":"tired","kind":"fatigue","threshold":0.6,"priority":3,"message":"pauza"}"""))
        val engine = FeedbackEngine(listOf(tired), FeedbackSettings(0.7, 6.0, 3.0))
        val said = ArrayList<String>()
        var t = 0.0
        for (amplitude in List(4) { 140.0 } + List(4) { 40.0 }) {
            t += 3.0
            engine.update(t, mapOf("shoulder" to 20.0), RepTimes(t - 2.9, t - 1.5, t, amplitude))?.let(said::add)
        }
        assertTrue("pauza" in said)
        assertEquals(emptyMap<String, Int>(), engine.summary())
    }

    @Test
    fun ruleWithGiveUpIsSaidOnceWhenThePersonCannotDoMore() {
        // Ca testele din tests/test_feedback.py: genuflexiuni până la 35°, pragul 45°.
        val deeper = parseRule(JSONObject("""{"id":"squat_deeper","kind":"rep","measure":"knee","stat":"peak","bad":"low",
            "threshold":45,"give_up_after":3,"priority":3,"message":"jos"}"""))
        fun said(peaks: List<Double>): List<String> {
            val engine = FeedbackEngine(listOf(deeper), FeedbackSettings(0.7, 6.0, 3.0))
            val messages = ArrayList<String>()
            var t = 0.0
            for (peak in peaks) for (k in 0 until 90) {
                val rep = if (k == 0 && t > 0) RepTimes(t - 3 + 1 / 30.0, t - 1.5, t, peak) else null // repetarea de dinainte
                engine.update(t, mapOf("knee" to peak * kotlin.math.sin(Math.PI * k / 90)), rep)?.let(messages::add)
                t += 1 / 30.0
            }
            return messages
        }
        assertEquals(listOf("jos"), said(List(12) { 35.0 }))
        assertEquals(listOf("jos", FeedbackEngine.GOOD_JOB, "jos"), said(listOf(35.0, 35.0, 60.0, 60.0, 60.0) + List(7) { 35.0 }))
    }

    @Test
    fun rangeRatioCatchesShouldersMovingMoreThanThePelvis() {
        // Ca testul din tests/test_feedback.py: bazinul și umerii merg stânga-dreapta o dată pe repetare.
        val sway = parseRule(JSONObject("""{"id":"shoulders_sway","kind":"rep","measure":"shoulder_x","over":"pelvis_x",
            "stat":"range_ratio","bad":"high","threshold":0.8,"priority":1,"message":"umeri"}"""))
        fun said(shoulderCm: Double, pelvisCm: Double): List<String> {
            val engine = FeedbackEngine(listOf(sway), FeedbackSettings(0.7, 6.0, 3.0))
            val messages = ArrayList<String>()
            var t = 0.0
            repeat(6) {
                for (k in 0 until 90) {
                    val phase = kotlin.math.sin(2 * Math.PI * k / 90)
                    val rep = if (k == 0 && t > 0) RepTimes(t - 3 + 1 / 30.0, t - 1.5, t, 10.0) else null
                    engine.update(t, mapOf("shoulder_x" to 50 + shoulderCm * phase, "pelvis_x" to 50 + pelvisCm * phase), rep)
                        ?.let(messages::add)
                    t += 1 / 30.0
                }
            }
            return messages
        }
        assertEquals(emptyList<String>(), said(3.0, 8.0))
        assertTrue("legănat", "umeri" in said(15.0, 4.0))
        assertTrue("doar umerii", "umeri" in said(10.0, 0.0))
    }

    @Test
    fun onceIsNotRepeatedUntilFixedThenPraiseThenFatigueOnRelapse() {
        // Ca testul din tests/test_feedback.py: genuflexiuni de 35° (prag 45°), corectate la 60°, apoi iar mici.
        val deeper = parseRule(JSONObject("""{"id":"squat_deeper","kind":"rep","measure":"knee","stat":"peak","bad":"low",
            "threshold":45,"once":true,"relapse":"tired","priority":3,"message":"jos"}"""))
        val tired = parseRule(JSONObject("""{"id":"tired","kind":"fatigue","threshold":0.6,"after_reps":100,"priority":3,"message":"pauza"}"""))
        fun said(peaks: List<Double>): List<String> {
            val engine = FeedbackEngine(listOf(deeper, tired), FeedbackSettings(0.7, 6.0, 3.0))
            val messages = ArrayList<String>()
            var t = 0.0
            for (peak in peaks) for (k in 0 until 90) {
                val rep = if (k == 0 && t > 0) RepTimes(t - 3 + 1 / 30.0, t - 1.5, t, peak) else null
                engine.update(t, mapOf("knee" to peak * kotlin.math.sin(Math.PI * k / 90)), rep)?.let(messages::add)
                t += 1 / 30.0
            }
            return messages
        }
        val small = List(4) { 35.0 }
        assertEquals(listOf("jos", FeedbackEngine.GOOD_JOB, "pauza", FeedbackEngine.GOOD_JOB),
            said(small + listOf(60.0, 60.0, 35.0, 35.0, 35.0, 60.0, 60.0, 60.0)))
        assertEquals(listOf("jos"), said(List(12) { 35.0 }))
        // Cu oboseala „o singură dată”: la a doua revenire nu se mai spune nimic.
        val tiredOnce = parseRule(JSONObject("""{"id":"tired","kind":"fatigue","threshold":0.6,"after_reps":100,"once":true,
            "priority":3,"message":"pauza"}"""))
        val engine = FeedbackEngine(listOf(deeper, tiredOnce), FeedbackSettings(0.7, 6.0, 3.0))
        val messages = ArrayList<String>()
        var t = 0.0
        for (peak in listOf(35.0, 35.0, 60.0, 60.0, 35.0, 35.0, 60.0, 60.0, 35.0, 35.0, 60.0, 60.0)) for (k in 0 until 90) {
            val rep = if (k == 0 && t > 0) RepTimes(t - 3 + 1 / 30.0, t - 1.5, t, peak) else null
            engine.update(t, mapOf("knee" to peak * kotlin.math.sin(Math.PI * k / 90)), rep)?.let(messages::add)
            t += 1 / 30.0
        }
        assertEquals(listOf("jos", FeedbackEngine.GOOD_JOB, "pauza", FeedbackEngine.GOOD_JOB), messages)
    }

    @Test
    fun calibratedRulesLoadForEveryExercise() {
        val json = java.io.File("../../config/feedback.json").takeIf { it.exists() }?.readText()
            ?: java.io.File("../config/feedback.json").readText()
        for (exercise in 1..5) {
            val (settings, rules) = loadRules(json, exercise)
            assertTrue(settings.holdS > 0)
            assertTrue("Es$exercise", rules.any { it.enabled && it.kind == "rep" || it.kind == "hold" })
            // Oboseala nu la rotația bazinului („except” din config, ca general_rules din Python).
            assertEquals("Es$exercise", exercise != 4, rules.any { it.kind == "fatigue" })
        }
    }

    @Test
    fun repCounterMatchesPython() {
        for (line in resource("reps.csv").trim().lines()) {
            val (exercise, expected, series) = line.split(";")
            val counter = RepCounter(Exercises.byId(exercise.toInt()).prominence)
            series.split(",").forEachIndexed { i, v -> counter.update(if (v == "nan") Double.NaN else v.toDouble(), i / 30.0) }
            assertEquals("Es$exercise", expected.toInt(), counter.count)
        }
    }

    @Test
    fun oneEuroSmoothsNoiseButFollowsSteps() {
        val filter = OneEuroFilter()
        var last = 0.0
        for (i in 0 until 60) last = filter.filter(doubleArrayOf(if (i % 2 == 0) 0.01 else -0.01), i / 30.0)[0]
        assertTrue("tremuratul scade", kotlin.math.abs(last) < 0.01)
        for (i in 60 until 120) last = filter.filter(doubleArrayOf(1.0), i / 30.0)[0]
        assertEquals("ajunge la noua poziție", 1.0, last, 0.01)
    }

    @Test
    fun recorderWritesDotDecimalsAndNullFramesEvenInRomanianLocale() {
        val previous = Locale.getDefault()
        Locale.setDefault(Locale.forLanguageTag("ro"))
        try {
            val recorder = Recorder()
            val points = FloatArray(Joints.VALUES) { 0.5f }
            assertEquals(0.0, recorder.add(1000, points, points)!!, 1e-9)
            recorder.add(1033, null, null)
            assertEquals(null, recorder.add(1033, points, points)) // același timp: ignorat
            val json = recorder.toJson(1, false, "Test \"Phone\"", mapOf("Ține coatele întinse." to 2))
            assertTrue(json.startsWith("{\"exercise\":1,\"mirrored\":false,\"device\":\"Test Phone\"," +
                "\"feedback\":{\"Ține coatele întinse.\":2},\"frames\":[{\"t\":0.0,\"image\":[0.5,"))
            JSONObject(json) // JSON valid
            assertTrue(json.endsWith(",{\"t\":0.033}]}"))
            assertFalse(json.contains("0,5"))
        } finally {
            Locale.setDefault(previous)
        }
    }

    @Test
    fun frameJudgement() {
        val image = FloatArray(Joints.VALUES) { 0.5f }
        val world = FloatArray(Joints.VALUES) { 0.9f }
        image[Joints.SHOULDER_L * 4 + 1] = 0.3f; image[Joints.SHOULDER_R * 4 + 1] = 0.3f
        image[Joints.HIP_L * 4 + 1] = 0.6f; image[Joints.HIP_R * 4 + 1] = 0.6f
        assertEquals(FrameStatus.OK, judgeFrame(image, world))
        assertEquals(FrameStatus.MISSING, judgeFrame(null, null))
        world[Joints.HIP_L * 4 + 3] = 0.2f
        assertEquals(FrameStatus.LOW_VISIBILITY, judgeFrame(image, world))
        world[Joints.HIP_L * 4 + 3] = 0.9f
        image[Joints.SHOULDER_L * 4 + 1] = 0.8f; image[Joints.SHOULDER_R * 4 + 1] = 0.8f
        assertEquals(FrameStatus.UPSIDE_DOWN, judgeFrame(image, world))
    }
}
