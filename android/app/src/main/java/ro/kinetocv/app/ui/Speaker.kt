package ro.kinetocv.app.ui

import android.content.Context
import android.content.pm.PackageManager
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.speech.tts.Voice
import android.util.Log
import java.util.Locale

/**
 * Vocea aplicației: pacientul stă la 2–3 m de telefon și nu poate citi ecranul, deci mesajele se și spun.
 *
 * - Folosește Google TTS dacă e instalat: motorul implicit al unor telefoane (ex. Samsung) nu are română.
 * - Alege cea mai naturală voce românească: cea neurală din rețea când telefonul e online, altfel cea mai bună
 *   voce instalată pe telefon.
 * - Vorbește puțin mai rar decât normal, ca mesajul să se înțeleagă de la distanță.
 *
 * Ce s-a ales (sau de ce nu merge) apare în [info] și în jurnalul telefonului (adb logcat -s KinetoVoice).
 */
class Speaker(context: Context, private val enabled: Boolean, private val onProblem: (String) -> Unit) : AutoCloseable {
    private val app = context.applicationContext
    private val main = Handler(Looper.getMainLooper())
    private val engine = GOOGLE_TTS.takeIf { installed(app, it) }
    @Volatile private var ready = false

    /** Ce voce se folosește, pe scurt, pentru ecran; null până pornește motorul. */
    @Volatile var info: String? = null
        private set

    private val tts: TextToSpeech = TextToSpeech(app, { status -> main.post { onInit(status) } }, engine)

    private fun onInit(status: Int) {
        if (status != TextToSpeech.SUCCESS) {
            problem("Vocea telefonului nu a pornit: mesajele apar doar pe ecran.")
            return
        }
        val romanian = Locale.forLanguageTag("ro-RO")
        val language = tts.setLanguage(romanian)
        if (language == TextToSpeech.LANG_MISSING_DATA || language == TextToSpeech.LANG_NOT_SUPPORTED) {
            problem(
                if (engine == null) "Telefonul nu are o voce în română. Instalează „Google Text-to-speech” din Magazin Play; " +
                    "până atunci, mesajele apar doar pe ecran."
                else "Vocea în română nu e descărcată. Setări › Ieșire text-în-vorbire › Google › Instalare date voce › " +
                    "Română. Până atunci, mesajele apar doar pe ecran."
            )
            return
        }
        bestVoice(romanian)?.let { tts.voice = it }
        tts.setSpeechRate(SPEECH_RATE)
        ready = true
        val chosen = tts.voice
        val kind = if (chosen?.isNetworkConnectionRequired == true) "neurală, din rețea" else "de pe telefon"
        info = "Voce: ${if (engine != null) "Google" else "telefon"}, română ($kind)"
        Log.i(TAG, "motor=${engine ?: "implicit"} voce=${chosen?.name} calitate=${chosen?.quality} " +
            "rețea=${chosen?.isNetworkConnectionRequired} voci_ro=${romanianVoices(romanian).map { it.name }}")
    }

    /** Cea mai bună calitate dintre vocile românești instalate; la egalitate, cea din rețea (neurală), dacă e internet. */
    private fun bestVoice(locale: Locale): Voice? {
        val online = online()
        return romanianVoices(locale)
            .filter { online || !it.isNetworkConnectionRequired }
            .maxWithOrNull(compareBy<Voice>({ it.quality }, { it.isNetworkConnectionRequired }, { -it.latency }))
    }

    private fun romanianVoices(locale: Locale): List<Voice> =
        runCatching { tts.voices.orEmpty() }.getOrDefault(emptySet())
            .filter { it.locale.language == locale.language && TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in it.features }

    private fun online(): Boolean {
        val connectivity = app.getSystemService(ConnectivityManager::class.java) ?: return false
        val network = connectivity.activeNetwork ?: return false
        return connectivity.getNetworkCapabilities(network)?.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED) == true
    }

    private fun problem(message: String) {
        Log.w(TAG, message)
        if (enabled) onProblem(message)
    }

    fun say(text: String) {
        if (ready && enabled) tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, text)
    }

    fun stop() {
        tts.stop()
    }

    override fun close() {
        tts.shutdown()
    }

    companion object {
        private const val TAG = "KinetoVoice"
        private const val GOOGLE_TTS = "com.google.android.tts"
        private const val SPEECH_RATE = 0.92f

        private fun installed(context: Context, pkg: String) =
            runCatching { context.packageManager.getPackageInfo(pkg, 0) }.isSuccess ||
                runCatching { context.packageManager.getApplicationInfo(pkg, PackageManager.GET_META_DATA) }.isSuccess
    }
}
