package com.sightsync.app

import android.content.Context

/**
 * Small, centralized wrapper around the user-adjustable settings the project's own synopsis
 * calls for ("adjustable distance, voice and volume"): the automatic-alert trigger distance,
 * whether alerts are muted, whether urgent alerts also vibrate, and the speech rate. Backed by
 * SharedPreferences so they survive app restarts; read from whichever camera pipeline's
 * background thread is currently running, written from the UI thread's settings dialog --
 * SharedPreferences' in-memory cache is safe to read concurrently like this without extra
 * locking.
 */
class AppSettings(context: Context) {
    private val prefs = context.applicationContext
        .getSharedPreferences("sightsync_settings", Context.MODE_PRIVATE)

    var mutedAlerts: Boolean
        get() = prefs.getBoolean(KEY_MUTED, false)
        set(value) = prefs.edit().putBoolean(KEY_MUTED, value).apply()

    var hapticEnabled: Boolean
        get() = prefs.getBoolean(KEY_HAPTIC, true)
        set(value) = prefs.edit().putBoolean(KEY_HAPTIC, value).apply()

    var triggerDistanceMeters: Float
        get() = prefs.getFloat(KEY_TRIGGER_DISTANCE, DEFAULT_TRIGGER_DISTANCE_M)
        set(value) = prefs.edit().putFloat(KEY_TRIGGER_DISTANCE, value).apply()

    var speechRate: Float
        get() = prefs.getFloat(KEY_SPEECH_RATE, 1.0f)
        set(value) = prefs.edit().putFloat(KEY_SPEECH_RATE, value).apply()

    companion object {
        const val DEFAULT_TRIGGER_DISTANCE_M = 1.5f
        const val MIN_TRIGGER_DISTANCE_M = 0.5f
        const val MAX_TRIGGER_DISTANCE_M = 3.0f

        private const val KEY_MUTED = "muted_alerts"
        private const val KEY_HAPTIC = "haptic_enabled"
        private const val KEY_TRIGGER_DISTANCE = "trigger_distance_m"
        private const val KEY_SPEECH_RATE = "speech_rate"
    }
}
