package com.sightsync.app

import android.content.Context
import android.os.Build
import android.os.PowerManager

/**
 * Phase 7's adaptive-performance piece: a phone that stays hot for a long time has its clock
 * speed throttled by Android itself, which shows up as lag. Rather than wait for that to
 * happen, this reads the system's own thermal status each cycle and recommends a minimum
 * spacing between inference cycles -- a soft, deliberate slow-down, chosen before Android's own
 * throttling would force a much worse one.
 *
 * The thermal-status API (PowerManager.getCurrentThermalStatus) only exists from Android 10
 * (API 29) onward; on older phones this always recommends the fastest interval, since there's
 * no way to ask the system how hot it is.
 */
class ThermalManager(context: Context) {

    private val powerManager = context.applicationContext
        .getSystemService(Context.POWER_SERVICE) as PowerManager

    /** Minimum milliseconds that must pass between the start of one inference cycle and the
     *  next. The detector's own natural pace (currently a few hundred ms per frame, see the
     *  implementation document) is usually already slower than even the hottest tier below, so
     *  this mostly matters as a deliberate extra brake under sustained heavy use, not as the
     *  everyday limiting factor. */
    fun recommendedIntervalMs(): Long {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return FAST_INTERVAL_MS

        return when (powerManager.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE,
            PowerManager.THERMAL_STATUS_LIGHT -> FAST_INTERVAL_MS // ~10 Hz ceiling
            PowerManager.THERMAL_STATUS_MODERATE -> MODERATE_INTERVAL_MS // ~7 Hz ceiling
            else -> SLOW_INTERVAL_MS // SEVERE/CRITICAL/EMERGENCY/SHUTDOWN -> ~5 Hz ceiling
        }
    }

    companion object {
        private const val FAST_INTERVAL_MS = 100L
        private const val MODERATE_INTERVAL_MS = 143L
        private const val SLOW_INTERVAL_MS = 200L
    }
}
