package ro.kinetocv.app.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.KeyboardArrowLeft
import androidx.compose.material.icons.automirrored.rounded.KeyboardArrowRight
import androidx.compose.material.icons.automirrored.rounded.TrendingDown
import androidx.compose.material.icons.automirrored.rounded.TrendingFlat
import androidx.compose.material.icons.automirrored.rounded.TrendingUp
import androidx.compose.material.icons.rounded.AccessibilityNew
import androidx.compose.material.icons.rounded.ArrowDownward
import androidx.compose.material.icons.rounded.ArrowUpward
import androidx.compose.material.icons.rounded.Balance
import androidx.compose.material.icons.rounded.Equalizer
import androidx.compose.material.icons.rounded.PanTool
import androidx.compose.material.icons.rounded.SyncAlt
import androidx.compose.material.icons.rounded.Straighten
import androidx.compose.material.icons.rounded.Timer
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch
import ro.kinetocv.app.data.RepDetail
import ro.kinetocv.app.ui.theme.LocalStatusColors
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.log10
import kotlin.math.pow

/** Ce înseamnă „mai bine” pentru un indice: bara mai mare, mai mică, sau niciuna (ritmul). */
private enum class Better { Higher, Lower, Neither }

/**
 * Propozițiile de sub grafic (TrendLine).
 * up / down: ultimele repetări s-au schimbat față de primele („Spre final...”).
 * higher / lower: începutul propoziției pentru repetările peste / sub valoarea obișnuită, urmat de
 *   repetările respective („Te-ai grăbit la” + „repetările 4–7”).
 * same: toate repetările au fost cam la fel.
 * notableAbs / notableRel: de la cât e o diferență care merită spusă: în unitatea indicelui și ca parte
 *   din valoarea obișnuită (contează cea mai mare dintre ele).
 */
private class Trend(
    val up: String, val down: String, val same: String,
    val higher: String, val lower: String,
    val notableAbs: Double, val notableRel: Double,
)

/** Un indice al repetărilor: o pagină din carusel. */
private class RepMetric(
    val title: String,
    val icon: ImageVector,
    val explain: String,
    val better: Better,
    val value: (RepDetail) -> Double?,
    val axis: ((Double) -> String)?, // eticheta axei; null = fără cifre (netezimea n-are o unitate pe înțelesul tuturor)
    val describe: (value: Double, mean: Double) -> String, // valoarea unei bare, în cuvinte
    val referenceLabel: String,
    val reference: (List<Double>) -> Double,
    val trend: Trend,
    val baseline: (List<Double>) -> Double = { 0.0 }, // de unde pornesc barele
    // Bare cu semn, din zero în sus sau în jos: etichetele părții de sus și de jos („stâng” la „drept”).
    // Propoziția spune doar încotro s-a compensat în general (media), sau că a fost aproximativ egal.
    val sides: Pair<String, String>? = null,
    // Două bare pe repetare: value în sus (partea de sus din sides), below în jos (cealaltă parte), ambele pozitive.
    val below: ((RepDetail) -> Double?)? = null,
)

private fun average(values: List<Double>) = values.average()

private val romanian: Locale = Locale.forLanguageTag("ro")

private fun metricsFor(exercise: Int): List<RepMetric> {
    val degrees: (Double) -> String = { String.format(romanian, "%.0f°", it) }
    // Virgulă zecimală, ca în română; pe axă, „2 s” în loc de „2,0 s”.
    val seconds: (Double) -> String = { String.format(romanian, if (it % 1.0 == 0.0) "%.0f s" else "%.1f s", it) }
    // La exercițiul 3 nu arătăm compensarea (nici la sesiunile vechi, care o au de la server; vezi src/features.py:
    // DISPLAY_COMPENSATION_ANGLE): cu camera în față, bazinul se rotește odată cu umerii și nicio măsură nu ține cu
    // nota medicilor. În locul ei: mâinile față de umeri și rotația spre fiecare parte (armTurnMetrics).
    // La 5, aplecarea în față se vede mai slab (depinde de adâncime), dar e o greșeală reală la pacienți.
    val compensated = when (exercise) {
        3 -> null
        4 -> "Cât s-au rotit umerii, care ar trebui să stea pe loc."
        5 -> "Cât s-a aplecat trunchiul în față."
        else -> "Cât s-a aplecat trunchiul în față sau în spate."
    }
    return listOf(
        RepMetric(
            "Amplitudinea", Icons.Rounded.Straighten, "Cât de amplă a fost mișcarea la fiecare repetare. Mai mult e mai bine.",
            Better.Higher, { it.rom }, degrees, { v, _ -> degrees(v) },
            "media primelor 3 repetări", { average(it.take(3)) },
            Trend("Spre final, mișcarea a crescut.", "Spre final, mișcarea a scăzut: poate fi oboseală.",
                "Ai păstrat aceeași mișcare pe toată seria.",
                "Mișcarea a fost mai amplă la", "Mișcarea a fost mai mică la",
                notableAbs = 4.0, notableRel = 0.15),
        ),
    ) + tempoMetrics(exercise, seconds) + listOfNotNull(
        // Netezimea (jerk-ul de la server) nu se arată: cu camera telefonului urmărește mai mult viteza decât netezimea.
        // O repetare rapidă are puține cadre și încape aproape toată în fereastra netezirii (0,5 s), deci iese „lină”;
        // la una lentă, zgomotul rămas e înmulțit cu durata la puterea a 5-a. Corelația cu durata repetării:
        // 0,8–0,9 pe sesiunile de pe telefon și pe KIMORE. Graficul spunea „mai lin” exact când te grăbeai.
        compensated?.let {
            RepMetric(
                "Compensarea", Icons.Rounded.AccessibilityNew, "$it Mai puțin e mai bine.",
                Better.Lower, { d -> d.compensation }, degrees, { v, _ -> degrees(v) }, "media seriei", ::average,
                Trend("Spre final ai compensat mai mult: poate fi oboseală.", "Spre final ai compensat mai puțin.",
                    "Ai compensat la fel pe toată seria.",
                    "Ai compensat mai mult la", "Ai compensat mai puțin la",
                    notableAbs = 1.5, notableRel = 0.3),
            )
        },
        sideMetric(exercise, degrees),
    ) + armTurnMetrics(exercise, degrees)
}

/**
 * Rotația trunchiului: cât de jos au stat mâinile față de umeri (au căzut în timp?) și cât te-ai rotit spre fiecare
 * parte, din poziția de start (o bară în sus spre stânga și una în jos spre dreapta, la fiecare repetare).
 */
private fun armTurnMetrics(exercise: Int, degrees: (Double) -> String): List<RepMetric> {
    if (exercise != 3) return emptyList()
    val cm: (Double) -> String = { String.format(romanian, "%.0f cm", it) }
    return listOf(
        RepMetric(
            "Mâinile față de umeri", Icons.Rounded.PanTool,
            "Cât de jos au stat mâinile (bastonul) sub nivelul umerilor la fiecare repetare. Mai puțin e mai bine.",
            Better.Lower, { d -> d.armHeight?.let { -it } }, cm,
            { v, _ -> if (v <= 0) "la nivelul umerilor" else "${cm(v)} sub umeri" }, "media seriei", ::average,
            Trend("Spre final, mâinile au coborât: poate fi oboseală.", "Spre final, mâinile au urcat.",
                "Mâinile au stat la aceeași înălțime pe toată seria.",
                "Mâinile au fost mai jos la", "Mâinile au fost mai sus la",
                notableAbs = 4.0, notableRel = 0.3),
        ),
        RepMetric(
            "Rotația spre fiecare parte", Icons.Rounded.SyncAlt,
            "Cât te-ai rotit din poziția de start: bara în sus spre stânga, bara în jos spre dreapta. Ideal, la fel de mult.",
            Better.Neither, { it.turnLeft }, degrees, { v, _ -> degrees(v) }, "poziția de start", { 0.0 },
            // 10°: diferența dintre medii de la care spunem că o parte a fost mai mare.
            Trend("", "", "Te-ai rotit aproximativ la fel în ambele părți.",
                "Te-ai rotit în general mai mult spre stânga.", "Te-ai rotit în general mai mult spre dreapta.",
                notableAbs = 10.0, notableRel = 0.0),
            sides = "stânga" to "dreapta", below = { it.turnRight },
        ),
    )
}

/**
 * Graficul stânga–dreapta: o bară pe repetare, în sus pentru stânga persoanei, în jos pentru dreapta (sideLean de la
 * server, vezi SIDE_LEAN în src/features.py). Propoziția numește repetările mai departe de 0 decât notableAbs.
 */
private fun sideMetric(exercise: Int, degrees: (Double) -> String): RepMetric? {
    fun metric(title: String, explain: String, even: String, left: String, right: String, reference: String,
               verdict: Triple<String, String, String>, sides: Pair<String, String>) = RepMetric(
        title, Icons.Rounded.Balance, "$explain Mai puțin e mai bine.", Better.Lower, { it.sideLean }, degrees,
        { v, _ ->
            when {
                abs(v) < 3 -> "$even (${degrees(abs(v))})"
                v > 0 -> "$left, ${degrees(v)}"
                else -> "$right, ${degrees(-v)}"
            }
        },
        reference, { 0.0 },
        // Doar două concluzii: încotro s-a compensat în general (media repetărilor, peste 5°) sau aproximativ egal.
        Trend("", "", verdict.first, verdict.second, verdict.third, notableAbs = 5.0, notableRel = 0.0),
        sides = sides,
    )
    return when (exercise) {
        1 -> metric("Care braț a urcat mai mult", "Cât a urcat brațul stâng față de cel drept. Bara în sus: stângul " +
            "a urcat mai mult; în jos: dreptul.", "aproape la fel de sus", "stângul a urcat mai mult", "dreptul a urcat mai mult",
            "brațele la fel de sus", Triple("Brațele au urcat aproximativ la fel.", "Ai compensat cu brațul stâng: " +
                "în general a urcat mai mult.", "Ai compensat cu brațul drept: în general a urcat mai mult."), "stâng" to "drept")
        2 -> metric("În ce parte te-ai înclinat mai mult", "Cât te-ai înclinat spre stânga față de spre dreapta. " +
            "Bara în sus: mai mult spre stânga; în jos: mai mult spre dreapta.", "aproape la fel în ambele părți",
            "mai mult spre stânga", "mai mult spre dreapta", "la fel în ambele părți",
            Triple("Te-ai înclinat aproximativ la fel în ambele părți.", "Ai compensat spre stânga: în general te-ai " +
                "înclinat mai mult într-acolo.", "Ai compensat spre dreapta: în general te-ai înclinat mai mult într-acolo."),
            "stânga" to "dreapta")
        5 -> metric("Pe ce picior te-ai lăsat", "Cât s-a înclinat trunchiul jos, spre un picior. Bara în sus: spre " +
            "piciorul stâng; în jos: spre cel drept.", "aproape egal pe ambele picioare", "spre piciorul stâng",
            "spre piciorul drept", "sprijin egal pe ambele picioare",
            Triple("Te-ai sprijinit aproximativ egal pe ambele picioare.", "Ai compensat pe piciorul stâng: în general " +
                "te-ai lăsat mai mult pe el.", "Ai compensat pe piciorul drept: în general te-ai lăsat mai mult pe el."),
            "stâng" to "drept")
        else -> null
    }
}

/**
 * Paginile cu timpii. Serverul dă, la fiecare repetare, timpul până la vârful unghiului principal (upS) și înapoi (downS).
 * Ce înseamnă depinde de exercițiu:
 * 1: vârful = brațele sus, deci upS = ridicarea, downS = coborârea.
 * 5: unghiul e flexia genunchilor, vârful = jos în genuflexiune, deci upS = coborârea, downS = ridicarea.
 * 2, 3, 4: repetarea e un du-te-vino între stânga și dreapta, fără „sus” și „jos”: arătăm durata întreagă.
 */
private fun tempoMetrics(exercise: Int, seconds: (Double) -> String): List<RepMetric> {
    fun page(title: String, icon: ImageVector, explain: String, value: (RepDetail) -> Double?, trend: Trend) =
        RepMetric(title, icon, "$explain Lent și controlat e mai bine decât repede.", Better.Neither, value, seconds,
            { v, _ -> seconds(v) }, "media seriei", ::average, trend)
    fun trend(up: String, down: String, same: String, slower: String, faster: String, notableAbs: Double = 0.3) =
        Trend(up, down, same, higher = slower, lower = faster, notableAbs = notableAbs, notableRel = 0.3)
    val raise = Icons.Rounded.ArrowUpward
    val lower = Icons.Rounded.ArrowDownward
    return when (exercise) {
        1 -> listOf(
            page("Ridicarea", raise, "Cât a durat ridicarea brațelor.", { it.upS },
                trend("Spre final ai ridicat brațele mai încet.", "Spre final ai ridicat brațele mai repede.",
                    "Ai ridicat brațele în același ritm.", "Ai ridicat brațele mai încet la", "Ai ridicat brațele mai repede la")),
            page("Coborârea", lower, "Cât a durat coborârea brațelor.", { it.downS },
                trend("Spre final ai coborât brațele mai încet.", "Spre final ai coborât brațele mai repede.",
                    "Ai coborât brațele în același ritm.", "Ai coborât brațele mai încet la", "Ai coborât brațele mai repede la")),
        )
        5 -> listOf(
            page("Coborârea", lower, "Cât a durat coborârea în genuflexiune.", { it.upS },
                trend("Spre final ai coborât mai încet.", "Spre final ai coborât mai repede.",
                    "Ai coborât în același ritm.", "Ai coborât mai încet la", "Ai coborât mai repede la")),
            page("Ridicarea", raise, "Cât a durat ridicarea din genuflexiune.", { it.downS },
                trend("Spre final te-ai ridicat mai încet.", "Spre final te-ai ridicat mai repede.",
                    "Te-ai ridicat în același ritm.", "Te-ai ridicat mai încet la", "Te-ai ridicat mai repede la")),
        )
        else -> listOf(
            page("Durata", Icons.Rounded.Timer, "Cât a durat fiecare repetare, dus și întors.",
                { d -> if (d.upS != null && d.downS != null) d.upS + d.downS else null },
                trend("Spre final, repetările au durat mai mult.", "Spre final, repetările au fost mai rapide.",
                    "Repetările au durat cam la fel.", "Ai lucrat mai încet la", "Te-ai grăbit la", notableAbs = 0.4)),
        )
    }
}

/**
 * Evoluția repetărilor dintr-o serie: o pagină pe indice (amplitudinea întâi), cu swipe sau cu săgeți.
 * Bara atinsă rămâne aleasă și când treci la alt indice, ca să vezi aceeași repetare din toate unghiurile.
 */
@Composable
fun RepetitionCharts(details: List<RepDetail>, exercise: Int, modifier: Modifier = Modifier) {
    val pages = remember(details, exercise) { metricsFor(exercise).filter { m -> details.count { m.value(it) != null } >= 2 } }
    if (pages.isEmpty()) return
    val pager = rememberPagerState { pages.size }
    val scope = rememberCoroutineScope()
    var selected by remember(details) { mutableStateOf<Int?>(null) }

    AppCard(modifier) {
        HorizontalPager(pager, pageSpacing = 32.dp, verticalAlignment = Alignment.Top) { page ->
            MetricPage(pages[page], details, selected) { tapped -> selected = if (selected == tapped) null else tapped }
        }
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            FilledTonalIconButton(
                onClick = { scope.launch { pager.animateScrollToPage(pager.currentPage - 1) } },
                enabled = pager.currentPage > 0,
                modifier = Modifier.size(52.dp),
            ) { Icon(Icons.AutoMirrored.Rounded.KeyboardArrowLeft, "Indicele anterior", Modifier.size(30.dp)) }
            Row(Modifier.weight(1f), horizontalArrangement = Arrangement.Center, verticalAlignment = Alignment.CenterVertically) {
                pages.forEachIndexed { i, metric ->
                    val current = i == pager.currentPage
                    Box(
                        Modifier.size(32.dp).clickable { scope.launch { pager.animateScrollToPage(i) } }
                            .semantics { contentDescription = "${metric.title}, pagina ${i + 1} din ${pages.size}" },
                        contentAlignment = Alignment.Center,
                    ) {
                        Box(
                            Modifier.size(if (current) 14.dp else 10.dp).background(
                                if (current) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant, CircleShape,
                            ),
                        )
                    }
                }
            }
            FilledTonalIconButton(
                onClick = { scope.launch { pager.animateScrollToPage(pager.currentPage + 1) } },
                enabled = pager.currentPage < pages.lastIndex,
                modifier = Modifier.size(52.dp),
            ) { Icon(Icons.AutoMirrored.Rounded.KeyboardArrowRight, "Indicele următor", Modifier.size(30.dp)) }
        }
    }
}

@Composable
private fun MetricPage(metric: RepMetric, details: List<RepDetail>, selected: Int?, onSelect: (Int) -> Unit) {
    val values = details.map(metric.value)
    val belowValues = metric.below?.let { details.map(it) }
    val known = values.filterNotNull()
    val mean = average(known)
    val reference = metric.reference(known)
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            IconBubble(metric.icon, size = 44.dp)
            Spacer(Modifier.width(12.dp))
            Text(metric.title, style = MaterialTheme.typography.titleLarge)
        }
        Text(metric.explain, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, minLines = 2)
        val value = selected?.let { values.getOrNull(it) }
        Text(
            when {
                selected == null -> "Atinge o bară ca să vezi repetarea."
                value == null -> "Repetarea ${selected + 1}: nemăsurată"
                belowValues != null && metric.sides != null -> "Repetarea ${selected + 1}: ${metric.sides.first} " +
                    "${metric.describe(value, mean)}, ${metric.sides.second} " +
                    (belowValues.getOrNull(selected)?.let { metric.describe(it, mean) } ?: "nemăsurată")
                else -> "Repetarea ${selected + 1}: ${metric.describe(value, mean)}"
            },
            style = MaterialTheme.typography.titleSmall,
            color = if (selected == null) MaterialTheme.colorScheme.onSurfaceVariant else MaterialTheme.colorScheme.onSurface,
        )
        RepBars(values, reference, metric.baseline(known), selected, onSelect, metric.axis,
            description = "${metric.title} pe repetări: " + values.joinToString { v -> v?.let { metric.axis?.invoke(it) ?: "" } ?: "–" },
            sides = metric.sides, below = belowValues)
        Row(verticalAlignment = Alignment.CenterVertically) {
            val dash = MaterialTheme.colorScheme.onSurfaceVariant
            Canvas(Modifier.width(28.dp).height(12.dp)) {
                drawLine(dash, Offset(0f, size.height / 2), Offset(size.width, size.height / 2), 2.dp.toPx(),
                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(6.dp.toPx(), 4.dp.toPx())))
            }
            Spacer(Modifier.width(8.dp))
            Text("Linia punctată: ${metric.referenceLabel}", style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        TrendLine(metric, values, belowValues)
    }
}

private fun median(values: List<Double>): Double {
    val sorted = values.sorted()
    val mid = sorted.size / 2
    return if (sorted.size % 2 == 1) sorted[mid] else (sorted[mid - 1] + sorted[mid]) / 2
}

/** „repetarea 8”, „repetările 4–7” sau „repetările 3–5, 9 și 19”; „mai multe repetări” când sunt prea multe grupuri. */
private fun repetitionList(numbers: List<Int>): String {
    val groups = ArrayList<String>()
    var start = numbers[0]
    var end = start
    for (n in numbers.drop(1) + Int.MIN_VALUE) { // ultimul element închide grupul în curs
        if (n == end + 1) {
            end = n
            continue
        }
        groups += if (start == end) "$start" else "$start–$end"
        start = n
        end = n
    }
    if (groups.size > 4) return "mai multe repetări"
    val list = if (groups.size == 1) groups[0] else groups.dropLast(1).joinToString(", ") + " și " + groups.last()
    return (if (numbers.size == 1) "repetarea " else "repetările ") + list
}

/**
 * Propoziția de sub grafic, față de valoarea obișnuită a seriei: mediana, pe care o repetare ieșită din comun n-o mută.
 * 1. Dacă ultima treime diferă de prima și schimbarea vine de la final: „Spre final...”.
 * 2. Altfel, repetările care ies din obișnuit, pe grupuri: „Te-ai grăbit la repetările 4–7.”
 *    La indicii cu „mai bine” se spune partea proastă (dacă nu există, cea bună); la ritm, amândouă.
 * 3. Altfel: repetările au fost cam la fel.
 * La graficele stânga–dreapta: doar încotro s-a compensat în general (media, peste notableAbs) sau aproximativ egal.
 */
@Composable
private fun TrendLine(metric: RepMetric, values: List<Double?>, below: List<Double?>? = null) {
    val status = LocalStatusColors.current
    val neutral = MaterialTheme.colorScheme.onSurfaceVariant
    val known = values.filterNotNull()
    val trend = metric.trend
    fun sentence(part: Pair<List<Int>, String>) = "${part.second} ${repetitionList(part.first)}."
    val (icon, color, text) = if (known.size < 3) {
        Triple(Icons.AutoMirrored.Rounded.TrendingFlat, neutral, "Prea puține repetări ca să vedem o tendință.")
    } else if (metric.sides != null) {
        // Doar două concluzii: încotro în general (media: sus minus jos), sau aproximativ egal.
        val lean = known.average() - (below?.filterNotNull()?.takeIf { it.isNotEmpty() }?.average() ?: 0.0)
        when {
            lean > trend.notableAbs -> Triple(Icons.Rounded.Equalizer, status.medium, trend.higher)
            lean < -trend.notableAbs -> Triple(Icons.Rounded.Equalizer, status.medium, trend.lower)
            else -> Triple(Icons.AutoMirrored.Rounded.TrendingFlat, status.good, trend.same)
        }
    } else {
        val typical = median(known)
        val notable = maxOf(trend.notableAbs, trend.notableRel * abs(typical))
        val third = maxOf(1, known.size / 3)
        val first = median(known.take(third))
        val last = median(known.takeLast(third))
        // Schimbarea vine de la final; un început diferit se spune la pasul 2, cu repetările lui.
        val endChanged = abs(last - first) >= notable && abs(first - typical) <= 2 * abs(last - typical)
        val higher = values.indices.filter { i -> values[i]?.let { it > typical + notable } == true }.map { it + 1 }
        val lower = values.indices.filter { i -> values[i]?.let { it < typical - notable } == true }.map { it + 1 }
        // Repetările și începutul propoziției lor; „rău” e partea care contează la indicii cu „mai bine”.
        val high = higher to trend.higher
        val low = lower to trend.lower
        val (bad, good) = if (metric.better == Better.Higher) low to high else high to low
        when {
            endChanged && last > first -> Triple(Icons.AutoMirrored.Rounded.TrendingUp,
                when (metric.better) { Better.Higher -> status.good; Better.Lower -> status.medium; Better.Neither -> neutral },
                trend.up)
            endChanged -> Triple(Icons.AutoMirrored.Rounded.TrendingDown,
                when (metric.better) { Better.Higher -> status.medium; Better.Lower -> status.good; Better.Neither -> neutral },
                trend.down)
            higher.isEmpty() && lower.isEmpty() -> Triple(Icons.AutoMirrored.Rounded.TrendingFlat,
                if (metric.better == Better.Neither) neutral else status.good, trend.same)
            metric.better == Better.Neither -> Triple(Icons.Rounded.Equalizer, neutral,
                listOf(low, high).filter { it.first.isNotEmpty() }.joinToString(" ") { sentence(it) })
            bad.first.isNotEmpty() -> Triple(Icons.Rounded.Equalizer, status.medium, sentence(bad))
            else -> Triple(Icons.Rounded.Equalizer, status.good, sentence(good))
        }
    }
    Row(verticalAlignment = Alignment.Top) {
        Icon(icon, null, Modifier.size(28.dp), tint = color)
        Spacer(Modifier.width(10.dp))
        Text(text, style = MaterialTheme.typography.bodyLarge, minLines = 2)
    }
}

private const val SIGNED_MIN_REACH = 10.0

/** O pas „rotund” pentru axă (1, 2, 2,5 sau 5 × 10ⁿ), ca două trepte să acopere valoarea maximă. */
private fun niceStep(max: Double): Double {
    val raw = (max / 2).coerceAtLeast(1e-6)
    val magnitude = 10.0.pow(floor(log10(raw)))
    return listOf(1.0, 2.0, 2.5, 5.0, 10.0).map { it * magnitude }.first { it >= raw }
}

/**
 * Câte o bară pe repetare, de la zero, cu linia de referință punctată. Atingerea unei bare o alege.
 * sides: barele pleacă din zero în sus sau în jos; axa e simetrică, cu partea de sus și de jos scrise la capete.
 */
@Composable
private fun RepBars(
    values: List<Double?>,
    reference: Double,
    baseline: Double,
    selected: Int?,
    onSelect: (Int) -> Unit,
    axis: ((Double) -> String)?,
    description: String,
    sides: Pair<String, String>? = null,
    below: List<Double?>? = null, // a doua bară a repetării, în jos (valori pozitive)
) {
    val bar = MaterialTheme.colorScheme.primary
    val faded = MaterialTheme.colorScheme.primary.copy(alpha = 0.3f)
    val second = MaterialTheme.colorScheme.tertiary
    val secondFaded = MaterialTheme.colorScheme.tertiary.copy(alpha = 0.3f)
    val grid = MaterialTheme.colorScheme.outlineVariant
    val missing = MaterialTheme.colorScheme.outline
    val dash = MaterialTheme.colorScheme.onSurface
    val labelStyle = MaterialTheme.typography.labelSmall.copy(color = MaterialTheme.colorScheme.onSurfaceVariant)
    val selectedStyle = labelStyle.copy(color = MaterialTheme.colorScheme.onSurface, fontWeight = FontWeight.Bold)
    val measurer = rememberTextMeasurer()
    val select by rememberUpdatedState(onSelect)
    val known = values.filterNotNull()
    val yMin: Double
    val yMax: Double
    val step: Double
    val signed = sides != null
    if (signed) {
        // Cel puțin ±10°, ca zgomotul de câteva grade să arate mic. niceStep dă mereu două trepte pe fiecare parte.
        val farthest = (known + (below?.filterNotNull() ?: emptyList())).maxOfOrNull { abs(it) } ?: 0.0
        val reach = maxOf(farthest, SIGNED_MIN_REACH) * 1.05
        step = niceStep(reach)
        yMax = step * ceil(reach / step)
        yMin = -yMax
    } else {
        val top = known.maxOrNull()?.let { maxOf(it, reference) } ?: (baseline + 1)
        val range = ((top - baseline) * 1.05).coerceAtLeast(1e-6)
        step = niceStep(range)
        yMin = baseline
        yMax = baseline + step * ceil(range / step)
    }
    val barFrom = if (signed) 0.0 else baseline

    Canvas(
        Modifier.fillMaxWidth().height(190.dp)
            .semantics { contentDescription = description }
            .pointerInput(values) {
                detectTapGestures { offset ->
                    val left = if (axis != null) 44.dp.toPx() else 4.dp.toPx()
                    val slot = (size.width - left) / values.size
                    val index = ((offset.x - left) / slot).toInt()
                    if (offset.x >= left && index in values.indices) select(index)
                }
            },
    ) {
        val left = if (axis != null) 44.dp.toPx() else 4.dp.toPx()
        val bottom = size.height - 24.dp.toPx()
        val topY = 8.dp.toPx()
        fun y(v: Double) = (bottom - (v - yMin) / (yMax - yMin) * (bottom - topY)).toFloat()

        // Liniile orizontale, cu cifre doar unde unitatea are sens. Cu semn: valorile fără minus, iar la capete partea.
        var v = yMin
        while (v <= yMax + 1e-9) {
            drawLine(grid, Offset(left, y(v)), Offset(size.width, y(v)), 1.dp.toPx())
            if (axis != null) {
                val label = when {
                    !signed -> axis(v)
                    v >= yMax - 1e-9 -> sides!!.first
                    v <= yMin + 1e-9 -> sides!!.second
                    else -> axis(abs(v))
                }
                val text = measurer.measure(label, labelStyle)
                drawText(text, topLeft = Offset(0f, (y(v) - text.size.height / 2).coerceIn(0f, size.height - text.size.height)))
            }
            v += step
        }

        val slot = (size.width - left) / values.size
        val width = minOf(slot * 0.62f, 36.dp.toPx())
        val labelEvery = if (values.size <= 12) 1 else if (values.size <= 24) 2 else 5
        values.forEachIndexed { i, value ->
            val center = left + slot * (i + 0.5f)
            val chosen = selected == null || selected == i
            val zero = y(barFrom)
            if (value == null) {
                drawLine(missing, Offset(center - width / 2, zero - 2.dp.toPx()), Offset(center + width / 2, zero - 2.dp.toPx()),
                    3.dp.toPx())
            } else {
                val height = abs(zero - y(value)).coerceAtLeast(3.dp.toPx())
                val barTop = if (value >= barFrom) zero - height else zero
                drawRoundRect(if (chosen) bar else faded, Offset(center - width / 2, barTop), Size(width, height),
                    CornerRadius(6.dp.toPx()))
            }
            below?.getOrNull(i)?.let { down -> // partea cealaltă, în jos, cu altă culoare
                val height = abs(zero - y(-down)).coerceAtLeast(3.dp.toPx())
                drawRoundRect(if (chosen) second else secondFaded, Offset(center - width / 2, zero), Size(width, height),
                    CornerRadius(6.dp.toPx()))
            }
            if ((i + 1) % labelEvery == 0 || i == 0 || selected == i) {
                val text = measurer.measure("${i + 1}", if (selected == i) selectedStyle else labelStyle)
                drawText(text, topLeft = Offset(center - text.size.width / 2, bottom + 4.dp.toPx()))
            }
        }
        drawLine(dash, Offset(left, y(reference)), Offset(size.width, y(reference)), 2.dp.toPx(),
            pathEffect = PathEffect.dashPathEffect(floatArrayOf(6.dp.toPx(), 4.dp.toPx())))
    }
}
