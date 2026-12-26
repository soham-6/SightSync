package com.sightsync.app

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager

/**
 * A short vibration pulse alongside urgent spoken alerts and a detected fall -- useful in a
 * loud environment where speech might be missed, and a second, independent channel of feedback
 * that doesn't depend on hearing at all. Respects [AppSettings.hapticEnabled].
 */
class HapticFeedback(context: Context, private val settings: AppSettings) {

    private val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        val manager = context.applicationContext
            .getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
        manager?.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.applicationContext.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
    }

    fun urgentPulse() {
        if (!settings.hapticEnabled) return
        vibrateOneShot(150)
    }

    fun fallPattern() {
        if (!settings.hapticEnabled) return
        val pattern = longArrayOf(0, 200, 150, 200, 150, 200)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            vibrator?.vibrate(VibrationEffect.createWaveform(pattern, -1))
        } else {
            @Suppress("DEPRECATION")
            vibrator?.vibrate(pattern, -1)
        }
    }

    private fun vibrateOneShot(durationMs: Long) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            vibrator?.vibrate(VibrationEffect.createOneShot(durationMs, VibrationEffect.DEFAULT_AMPLITUDE))
        } else {
            @Suppress("DEPRECATION")
            vibrator?.vibrate(durationMs)
        }
    }
}
