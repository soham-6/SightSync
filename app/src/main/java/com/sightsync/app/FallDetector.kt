package com.sightsync.app

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.sqrt

/**
 * Phase 9 stretch goal: a simple free-fall-then-impact accelerometer pattern, the same basic
 * approach described in the project's own synopsis. A phone in normal use reads about 9.8 m/s^2
 * of combined acceleration (gravity) at all times; a phone that is genuinely falling reads
 * close to 0 (everything is falling together, so the accelerometer briefly stops "feeling"
 * gravity), and hitting the ground produces a short, sharp spike well above normal. Requiring
 * both, in that order, within a plausible time window, is what tells a real fall apart from
 * just setting the phone down quickly or normal walking jostle.
 */
class FallDetector(
    context: Context,
    private val onFallDetected: () -> Unit
) : SensorEventListener {

    private val sensorManager = context.applicationContext
        .getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val accelerometer: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

    private var inFreeFall = false
    private var freeFallStartMs = 0L

    fun start() {
        accelerometer?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
    }

    fun stop() {
        sensorManager.unregisterListener(this)
        inFreeFall = false
    }

    override fun onSensorChanged(event: SensorEvent) {
        val x = event.values[0]
        val y = event.values[1]
        val z = event.values[2]
        val magnitude = sqrt(x * x + y * y + z * z)
        val nowMs = System.currentTimeMillis()

        if (magnitude < FREE_FALL_THRESHOLD_MPS2) {
            if (!inFreeFall) {
                inFreeFall = true
                freeFallStartMs = nowMs
            }
            return
        }

        if (inFreeFall) {
            val fellForMs = nowMs - freeFallStartMs
            inFreeFall = false
            val plausibleFallDuration = fellForMs in MIN_FREEFALL_MS..MAX_FREEFALL_MS
            if (plausibleFallDuration && magnitude > IMPACT_THRESHOLD_MPS2) {
                onFallDetected()
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
        // Not needed: a fall is a large, unambiguous signal, not something sensor accuracy
        // drift at normal walking speeds would meaningfully affect.
    }

    companion object {
        private const val FREE_FALL_THRESHOLD_MPS2 = 2.0f
        private const val IMPACT_THRESHOLD_MPS2 = 25.0f
        private const val MIN_FREEFALL_MS = 100L
        private const val MAX_FREEFALL_MS = 1_000L
    }
}
