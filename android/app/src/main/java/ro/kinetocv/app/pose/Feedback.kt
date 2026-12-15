package ro.kinetocv.app.pose

import org.json.JSONObject
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2

/*
 * Feedback-ul live, portat din src/feedback.py: măsurile pe cadru și motorul de reguli.
 * Regulile și pragurile vin din config/feedback.json (calibrat pe KIMORE de scripts/calibrate_feedback.py),
 * copiat în aplicație la build. Testele (LiveAnalysisTest) verifică că dă aceleași mesaje ca Python.
 */

/** Numele măsurilor, în ordinea din Python (MEASURES). */
val MEASURES = listOf(
    "shoulder", "shoulder_diff", "elbow", "tilt", "lean", "pelvis_shift", "shoulder_rotation", "pelvis_rotation",
    "wrist_height", "knee", "knee_diff", "knee_ratio",
)

/** Măsurile din imagine (IMAGE_MEASURES din Python): umerii și bazinul pe lățimea imaginii, în procente. */
val IMAGE_MEASURES = listOf("shoulder_x", "pelvis_x")

/**
 * image_measures din src/feedback.py. Pozițiile 3D sunt față de mijlocul bazinului, deci o deplasare laterală se vede
 * doar față de altceva; gleznele sunt prea prost estimate, camera stă pe loc.
 */
fun imageMeasures(image: FloatArray): Map<String, Double> = mapOf(
    "shoulder_x" to 100 * (image[Joints.SHOULDER_L * 4].toDouble() + image[Joints.SHOULDER_R * 4].toDouble()) / 2,
    "pelvis_x" to 100 * (image[Joints.HIP_L * 4].toDouble() + image[Joints.HIP_R * 4].toDouble()) / 2,
)

private val ROTATIONS = setOf("shoulder_rotation", "pelvis_rotation")

private fun degrees(radians: Double) = radians * 180.0 / PI

/** np.fmin: dacă una din valori lipsește, o ia pe cealaltă. */
private fun fmin(a: Double, b: Double) = when {
    a.isNaN() -> b
    b.isNaN() -> a
    else -> minOf(a, b)
}

/** Măsurile pentru reguli dintr-un cadru (puncte world netezite). Unghiuri în grade, distanțe în cm. */
fun frameMeasures(world: FloatArray, mirrored: Boolean): Map<String, Double> {
    fun j(i: Int) = jointAt(world, i, mirrored)
    val shoulderL = angleAt(j(Joints.ELBOW_L), j(Joints.SHOULDER_L), j(Joints.HIP_L))
    val shoulderR = angleAt(j(Joints.ELBOW_R), j(Joints.SHOULDER_R), j(Joints.HIP_R))
    val elbowL = angleAt(j(Joints.SHOULDER_L), j(Joints.ELBOW_L), j(Joints.WRIST_L))
    val elbowR = angleAt(j(Joints.SHOULDER_R), j(Joints.ELBOW_R), j(Joints.WRIST_R))
    val kneeL = 180 - angleAt(j(Joints.HIP_L), j(Joints.KNEE_L), j(Joints.ANKLE_L))
    val kneeR = 180 - angleAt(j(Joints.HIP_R), j(Joints.KNEE_R), j(Joints.ANKLE_R))
    val shoulders = (j(Joints.SHOULDER_L) + j(Joints.SHOULDER_R)) / 2.0
    val hips = (j(Joints.HIP_L) + j(Joints.HIP_R)) / 2.0
    val ankles = (j(Joints.ANKLE_L) + j(Joints.ANKLE_R)) / 2.0
    val wrists = (j(Joints.WRIST_L) + j(Joints.WRIST_R)) / 2.0
    val trunk = shoulders - hips
    val shoulderLine = j(Joints.SHOULDER_L) - j(Joints.SHOULDER_R)
    val hipLine = j(Joints.HIP_L) - j(Joints.HIP_R)
    return mapOf(
        "shoulder" to (shoulderL + shoulderR) / 2,
        "shoulder_diff" to abs(shoulderL - shoulderR),
        "elbow" to fmin(elbowL, elbowR),
        "tilt" to degrees(atan2(trunk.x, trunk.y)),
        "lean" to degrees(atan2(-trunk.z, trunk.y)),
        "pelvis_shift" to 100 * (hips.x - ankles.x),
        "shoulder_rotation" to degrees(atan2(shoulderLine.z, shoulderLine.x)),
        "pelvis_rotation" to degrees(atan2(hipLine.z, hipLine.x)),
        "wrist_height" to 100 * (wrists.y - shoulders.y),
        "knee" to (kneeL + kneeR) / 2,
        "knee_diff" to abs(kneeL - kneeR),
        "knee_ratio" to (j(Joints.KNEE_L).x - j(Joints.KNEE_R).x) / (j(Joints.ANKLE_L).x - j(Joints.ANKLE_R).x),
    )
}

/** Unghiul principal al fiecărui exercițiu, printre măsuri (PRIMARY_MEASURE din src/session.py). */
fun primaryMeasure(exercise: Int) = when (exercise) {
    1 -> "shoulder"
    2, 4 -> "tilt"
    3 -> "shoulder_rotation"
    5 -> "knee"
    else -> error("exercițiu necunoscut: $exercise")
}

data class Rule(
    val id: String,
    val kind: String,
    val measure: String?,
    val stat: String?,
    val relative: Boolean,
    val bad: String?,
    val threshold: Double?,
    val priority: Int,
    val message: String,
    val enabled: Boolean,
    val giveUpAfter: Int? = null, // după mesaj, câte repetări are persoana să corecteze; apoi regula tace
    val over: String? = null, // range_ratio: măsura față de care se compară mișcarea
    val repNeeded: Int? = null, // câte repetări greșite din 3 cere regula; null = cât spun setările
    val reminders: Int = 0, // giveUpAfter: de câte ori se mai amintește înainte să tacă
    val afterReps: Int = 3, // fatigue: după câte repetări (și față de media lor)
    val once: Boolean = false, // spusă o dată, tace până la corectare
    val relapse: String? = null, // după corectare, dacă greșeala revine: se spune mesajul regulii cu acest id
)

/** repNeeded: câte repetări greșite din ultimele 3 trebuie ca să sune o corectură (rep_needed din config). */
data class FeedbackSettings(val holdS: Double, val repeatS: Double, val gapS: Double, val repNeeded: Int = 2)

/** O repetare, în secunde (RepTimes din Python). */
data class RepTimes(val start: Double, val peak: Double, val end: Double, val amplitude: Double)

fun parseRule(o: JSONObject) = Rule(
    id = o.getString("id"),
    kind = o.getString("kind"),
    measure = o.optString("measure").ifEmpty { null },
    stat = o.optString("stat").ifEmpty { null },
    relative = o.optBoolean("relative", false),
    bad = o.optString("bad").ifEmpty { null },
    threshold = if (o.has("threshold") && !o.isNull("threshold")) o.getDouble("threshold") else null,
    priority = o.getInt("priority"),
    message = o.getString("message"),
    enabled = o.optBoolean("enabled", true),
    giveUpAfter = if (o.has("give_up_after")) o.getInt("give_up_after") else null,
    over = o.optString("over").ifEmpty { null },
    repNeeded = if (o.has("rep_needed")) o.getInt("rep_needed") else null,
    reminders = o.optInt("reminders", 0),
    afterReps = o.optInt("after_reps", 3),
    once = o.optBoolean("once", false),
    relapse = o.optString("relapse").ifEmpty { null },
)

fun parseSettings(o: JSONObject) =
    FeedbackSettings(o.getDouble("hold_s"), o.getDouble("repeat_s"), o.getDouble("gap_s"), o.optInt("rep_needed", 2))

/** Regulile unui exercițiu și setările, din textul lui config/feedback.json. */
fun loadRules(json: String, exercise: Int): Pair<FeedbackSettings, List<Rule>> {
    val config = JSONObject(json)
    val rules = config.getJSONObject("exercises").getJSONArray(exercise.toString()).let { a -> List(a.length()) { parseRule(a.getJSONObject(it)) } } +
        config.getJSONArray("general").let { a ->
            // Fără regulile comune care au exercițiul în „except” (general_rules din Python).
            List(a.length()) { a.getJSONObject(it) }
                .filter { o -> o.optJSONArray("except")?.let { ex -> (0 until ex.length()).none { ex.getInt(it) == exercise } } ?: true }
                .map(::parseRule)
        }
    return parseSettings(config.getJSONObject("settings")) to rules
}

private fun median(values: List<Double>): Double {
    if (values.isEmpty()) return Double.NaN
    val sorted = values.sorted()
    val mid = sorted.size / 2
    return if (sorted.size % 2 == 1) sorted[mid] else (sorted[mid - 1] + sorted[mid]) / 2
}

/** Motorul de reguli (FeedbackEngine din src/feedback.py), aceeași logică pas cu pas. */
class FeedbackEngine(rules: List<Rule>, private val settings: FeedbackSettings) {
    private val rules = rules.filter { it.enabled }
    var baseline: Map<String, Double>? = null
        private set
    private val counts = LinkedHashMap<String, Int>()
    private val history = ArrayDeque<Pair<Double, Map<String, Double>>>()
    private val recent = HashMap<String, ArrayDeque<Boolean>>()
    private val heldSince = HashMap<String, Double>()
    private val spokenAt = HashMap<String, Double>()
    private var lastMessageT = Double.NEGATIVE_INFINITY
    private var lastRepT: Double? = null
    private val amplitudes = ArrayList<Double>()
    private val corrected = HashSet<String>()
    private val waiting = HashMap<String, Int>() // reguli cu giveUpAfter spuse de curând: câte repetări greșite au urmat
    private val givenUp = HashSet<String>() // reguli ignorate de persoană: tac până la finalul sesiunii
    private val reminded = HashMap<String, Int>() // reguli cu reminders: câte amintiri s-au dat deja
    private val silenced = HashSet<String>() // reguli cu once spuse: tac până când persoana se corectează
    private val fixed = HashSet<String>() // reguli cu relapse corectate: dacă greșeala revine, se spune relapse

    fun setBaseline(frames: List<Map<String, Double>>) {
        baseline = (MEASURES + IMAGE_MEASURES).associateWith { m -> median(frames.mapNotNull { it[m] }.filter { it.isFinite() }) }
    }

    private fun value(rule: Rule, raw: Double): Double {
        val base = baseline
        if (!rule.relative || base == null) return raw
        var difference = raw - (base[rule.measure] ?: Double.NaN)
        if (rule.measure in ROTATIONS) difference = ((difference + 180) % 360 + 360) % 360 - 180 // ca % din Python
        return difference
    }

    /** measures = null pentru un cadru respins; rep != null când tocmai s-a încheiat o repetare. */
    fun update(t: Double, measures: Map<String, Double>?, rep: RepTimes? = null): String? {
        if (lastRepT == null) lastRepT = t
        if (measures != null) history.addLast(t to measures)
        while (history.isNotEmpty() && history.first().first < t - HISTORY_S) history.removeFirst()

        val alerts = ArrayList<Alert>()
        for (rule in rules) {
            when (rule.kind) {
                "hold" -> checkHold(rule, t, measures)?.let(alerts::add)
                "idle" -> if (t - lastRepT!! >= rule.threshold!!) {
                    alerts.add(Alert(rule))
                    lastRepT = t
                }
            }
        }
        if (rep != null) {
            lastRepT = t
            amplitudes.add(rep.amplitude)
            for (rule in rules) checkRep(rule, rep)?.let(alerts::add)
        }
        return choose(t, alerts)
    }

    // after: oboseala spusă în locul corecturii regulii cu acest id (relapse)
    private class Alert(val rule: Rule?, val message: String = rule!!.message, val priority: Int = rule!!.priority,
                        val after: String? = null)

    private fun checkHold(rule: Rule, t: Double, measures: Map<String, Double>?): Alert? {
        if (measures == null || baseline == null) {
            heldSince.remove(rule.id)
            return null
        }
        val deviation = abs(value(rule, measures[rule.measure] ?: Double.NaN))
        if (!deviation.isFinite()) return null
        if (rule.threshold == null || deviation <= rule.threshold) {
            heldSince.remove(rule.id)
            return null
        }
        val since = heldSince.getOrPut(rule.id) { t }
        return if (t - since >= settings.holdS) Alert(rule) else null
    }

    private fun repStat(rule: Rule, rep: RepTimes): Double {
        val window = history.filter { (t, _) -> t >= rep.start && t <= rep.end }
            .mapNotNull { (t, m) -> m[rule.measure]?.takeIf { it.isFinite() }?.let { t to value(rule, it) } }
        if (window.isEmpty()) return Double.NaN
        fun at(time: Double) = window.minBy { abs(it.first - time) }.second // primul cel mai apropiat, ca np.argmin
        val values = window.map { it.second }
        if (rule.stat == "range_ratio") { // cât s-a mișcat o măsură față de alta (ex. umerii față de bazin, lateral)
            val other = history.filter { (t, _) -> t >= rep.start && t <= rep.end }
                .mapNotNull { (_, m) -> m[rule.over]?.takeIf { it.isFinite() } }
            if (other.isEmpty()) return Double.NaN
            return (values.max() - values.min()) / maxOf(other.max() - other.min(), RATIO_FLOOR)
        }
        return when (rule.stat) {
            "peak" -> at(rep.peak)
            "min" -> values.min()
            "median" -> median(values)
            "max" -> values.max()
            "range" -> values.max() - values.min()
            else -> {
                if (amplitudes.size < 2) return Double.NaN // prima repetare pornește din centru
                val oneSide = at(rep.peak)
                val otherSide = -at(rep.start)
                when (rule.stat) {
                    "both_sides" -> minOf(oneSide, otherSide)
                    "sides_diff" -> abs(oneSide - otherSide)
                    else -> error("stat necunoscut: ${rule.stat}")
                }
            }
        }
    }

    private fun checkRep(rule: Rule, rep: RepTimes): Alert? {
        val wrong = when (rule.kind) {
            "rep" -> {
                val v = repStat(rule, rep)
                if (!v.isFinite() || rule.threshold == null) return null
                if (rule.bad == "low") v < rule.threshold else v > rule.threshold
            }
            "too_fast" -> {
                // Implicit: durata urcării, prea scurtă. stat speed: viteza ei (grade pe secundă), prea mare.
                val up = rep.peak - rep.start
                val threshold = rule.threshold ?: return null
                if (rule.stat == "speed") (if (up > 0) rep.amplitude / up else Double.POSITIVE_INFINITY) > threshold
                else up < threshold
            }
            // Abia după afterReps repetări, față de media lor: oboseala e o scădere după o serie bună.
            "fatigue" -> amplitudes.size > rule.afterReps &&
                rep.amplitude < rule.threshold!! * amplitudes.take(rule.afterReps).average()
            else -> return null
        }
        val last = recent.getOrPut(rule.id) { ArrayDeque() }
        last.addLast(wrong)
        if (last.size > 3) last.removeFirst()
        if (rule.id in givenUp) return null
        val waited = waiting[rule.id]
        if (waited != null) { // mesajul a fost spus: persoana are giveUpAfter repetări să corecteze
            if (wrong) {
                waiting[rule.id] = waited + 1
                if (waited + 1 >= rule.giveUpAfter!!) {
                    waiting.remove(rule.id)
                    val done = reminded[rule.id] ?: 0
                    if (done < rule.reminders) { // încă o amintire, apoi încă giveUpAfter repetări
                        reminded[rule.id] = done + 1
                        return Alert(rule)
                    }
                    givenUp.add(rule.id) // atâta poate: nu i se mai spune
                }
                return null
            }
            waiting.remove(rule.id)
        }
        // Ritmul și oboseala sunt tipare: 2 repetări din 3. Corecturile de poziție: după repNeeded repetări greșite.
        // O regulă își poate pune propriul repNeeded (ex. adâncimea, unde o repetare mică e adesea începutul sau finalul).
        val needed = if (rule.kind in PATTERN_KINDS) 2 else rule.repNeeded ?: settings.repNeeded
        if (wrong) {
            if (rule.id in silenced || last.count { it } < needed) return null // once: nu se repetă până la corectare
            if (rule.id in fixed && rule.relapse != null) { // s-a corectat, apoi a revenit: oboseala, nu corectura
                rules.firstOrNull { it.id == rule.relapse }?.let { other ->
                    if (other.once && other.id in silenced) { // oboseala s-a spus deja: regula așteaptă în tăcere corectarea
                        fixed.remove(rule.id)
                        silenced.add(rule.id)
                        corrected.add(rule.id)
                        return null
                    }
                    return Alert(other, other.message, rule.priority, after = rule.id)
                }
            }
            return Alert(rule)
        }
        if (rule.id in corrected && last.size >= 2 && last.takeLast(2).none { it }) {
            corrected.remove(rule.id)
            silenced.remove(rule.id)
            if (rule.relapse != null) fixed.add(rule.id)
            spokenAt.remove(rule.message) // dacă greșeala revine, se spune imediat, nu după repeatS
            return Alert(null, GOOD_JOB, 4)
        }
        return null
    }

    private fun choose(t: Double, alerts: List<Alert>): String? {
        if (alerts.isEmpty() || t - lastMessageT < settings.gapS) return null
        val fresh = alerts.filter { t - (spokenAt[it.message] ?: Double.NEGATIVE_INFINITY) >= settings.repeatS }
        if (fresh.isEmpty()) return null
        val chosen = fresh.minBy { it.priority } // primul dintre cei cu prioritatea cea mai mare, ca min din Python
        spokenAt[chosen.message] = t
        lastMessageT = t
        chosen.rule?.let { rule ->
            counts[rule.id] = (counts[rule.id] ?: 0) + 1
            if (rule.kind == "rep") corrected.add(rule.id)
            if (rule.giveUpAfter != null) waiting[rule.id] = 0
            if (rule.once) silenced.add(rule.id)
        }
        chosen.after?.let { // oboseala spusă în locul unei corecturi: regula aceea așteaptă din nou corectarea
            fixed.remove(it)
            silenced.add(it)
            corrected.add(it)
        }
        return chosen.message
    }

    /** {mesaj: de câte ori a fost spus}, de la cel mai des, fără regulile din SUMMARY_SKIP (ca summary din Python). */
    fun summary(): Map<String, Int> {
        val byId = rules.associateBy { it.id }
        return counts.entries.sortedByDescending { it.value }
            .filter { byId.getValue(it.key).kind !in SUMMARY_SKIP }
            .associate { byId.getValue(it.key).message to it.value }
    }

    companion object {
        const val GOOD_JOB = "Bine, așa!"
        /** Regulile spuse live, dar care nu intră în „Ce poți îmbunătăți” (sfatul de pauză nu e ceva de îmbunătățit). */
        val SUMMARY_SKIP = setOf("fatigue")
        /** Reguli care cer mereu 2 repetări greșite din 3 (ritmul și oboseala sunt tipare, nu o singură repetare). */
        val PATTERN_KINDS = setOf("too_fast", "fatigue")
        const val HISTORY_S = 20.0
        /** range_ratio: mișcarea de referință contează cel puțin atât (în unitatea ei), ca să nu împărțim la zero. */
        const val RATIO_FLOOR = 1.0
    }
}
