package com.sightsync.app

import android.content.Context
import android.media.AudioManager
import android.speech.tts.TextToSpeech
import android.util.Log
import java.util.Locale

/**
 * Phase 6: turns a decided [Alert] into actual offline speech. Wraps Android's own built-in
 * TextToSpeech engine -- no network connection or cloud service involved, matching the
 * project's offline-first design principle.
 *
 * Urgent alerts (something very close) interrupt whatever is currently being said
 * (QUEUE_FLUSH); routine ones wait politely behind anything already queued (QUEUE_ADD), so a
 * string of ordinary alerts doesn't talk over itself.
 */
class SpeechManager(context: Context) {

    private val appContext = context.applicationContext
    private val audioManager = appContext.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private var ready = false
    private var utteranceCounter = 0L

    // Anything spoken in the brief window before the engine finishes initializing would
    // otherwise just be silently dropped -- including, worst case, the very first "camera
    // active" announcement a user relies on to know the app has actually started. Queued here
    // and flushed in the init listener instead.
    private val pendingBeforeReady = mutableListOf<Pair<String, Boolean>>()

    // TextToSpeech's init listener fires asynchronously (after its internal service connection
    // completes), always later than this constructor call returns, so `tts` is already assigned
    // by the time the lambda below runs.
    private val tts: TextToSpeech = TextToSpeech(appContext) { status ->
        ready = status == TextToSpeech.SUCCESS
        if (ready) {
            tts.language = Locale.US
            pendingBeforeReady.forEach { (text, urgent) -> speakNow(text, urgent) }
            pendingBeforeReady.clear()
        } else {
            Log.e(TAG, "TextToSpeech initialization failed (status=$status)")
        }
    }

    fun speak(alert: Alert) {
        speakText(formatAlert(alert), alert.urgent)
    }

    fun speakText(text: String, urgent: Boolean) {
        if (!ready) {
            pendingBeforeReady.add(text to urgent)
            return
        }
        speakNow(text, urgent)
    }

    fun setSpeechRate(rate: Float) {
        tts.setSpeechRate(rate)
    }

    private fun speakNow(text: String, urgent: Boolean) {
        @Suppress("DEPRECATION")
        audioManager.requestAudioFocus(
            null, AudioManager.STREAM_MUSIC, AudioManager.AUDIOFOCUS_GAIN_TRANSIENT
        )
        val mode = if (urgent) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        tts.speak(text, mode, null, "sightsync-${utteranceCounter++}")
    }

    private fun formatAlert(alert: Alert): String {
        val zoneWord = when (alert.zone) {
            Zone.LEFT -> "left"
            Zone.AHEAD -> "ahead"
            Zone.RIGHT -> "right"
        }
        val distance = alert.distanceMeters
        return if (distance != null) {
            "${alert.label}, $zoneWord, ${"%.1f".format(distance)} metres"
        } else {
            "${alert.label}, $zoneWord"
        }
    }

    fun shutdown() {
        @Suppress("DEPRECATION")
        audioManager.abandonAudioFocus(null)
        tts.stop()
        tts.shutdown()
    }

    companion object {
        private const val TAG = "SpeechManager"
    }
}
