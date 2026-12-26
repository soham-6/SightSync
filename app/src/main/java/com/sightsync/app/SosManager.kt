package com.sightsync.app

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.telephony.SmsManager
import android.util.Log
import androidx.core.content.ContextCompat

/**
 * Phase 9 stretch goal: what happens after [FallDetector] thinks it has seen a real fall.
 * Rather than send an emergency text immediately off one sensor reading (which can and does
 * false-trigger -- dropping the phone hard, sitting down quickly), it announces the fall out
 * loud and counts down, giving the user a chance to cancel if they're actually fine.
 *
 * The emergency contact's phone number is stored locally in SharedPreferences -- never sent
 * anywhere except in the SOS text itself, and only to the one number the user saved.
 */
class SosManager(
    private val context: Context,
    private val speech: SpeechManager
) {
    private val appContext = context.applicationContext
    private val handler = Handler(Looper.getMainLooper())
    private val prefs = appContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private var cancelled = false
    private var countdownActive = false

    fun isCountdownActive(): Boolean = countdownActive

    fun getContactNumber(): String? = prefs.getString(KEY_CONTACT_NUMBER, null)

    fun setContactNumber(number: String) {
        prefs.edit().putString(KEY_CONTACT_NUMBER, number).apply()
    }

    /** Started automatically by [FallDetector] when the accelerometer pattern looks like a
     *  real fall. */
    fun triggerFallSos() {
        startCountdown(
            announcement = "Fall detected. Sending an S O S message in $COUNTDOWN_SECONDS seconds. " +
                "Tap cancel to stop it.",
            messageBody = "SightSync SOS: a possible fall was detected. Please check on me."
        )
    }

    /**
     * Started directly by the user tapping the "Send SOS" button -- a manual panic button,
     * independent of fall detection entirely. This is what actually makes the saved emergency
     * contact number useful day to day: fall detection is inherently hard to get perfectly
     * right (it can miss a real fall or mistake a hard sit-down for one), but a button the user
     * presses on purpose works every time, and is also the only practical way to confirm the
     * whole saved-number-to-sent-SMS path genuinely works without actually falling over.
     */
    fun triggerManualSos() {
        startCountdown(
            announcement = "Sending an S O S message in $COUNTDOWN_SECONDS seconds. Tap cancel to stop it.",
            messageBody = "SightSync SOS: I may need help. Please check on me."
        )
    }

    private fun startCountdown(announcement: String, messageBody: String) {
        if (countdownActive) return
        cancelled = false
        countdownActive = true
        speech.speakText(announcement, urgent = true)
        handler.postDelayed({
            countdownActive = false
            if (!cancelled) sendSos(messageBody)
        }, COUNTDOWN_SECONDS * 1_000L)
    }

    fun cancel() {
        if (!countdownActive) return
        cancelled = true
        countdownActive = false
        speech.speakText("S O S cancelled.", urgent = true)
    }

    private fun sendSos(messageBody: String) {
        val number = getContactNumber()
        if (number.isNullOrBlank()) {
            speech.speakText("No emergency contact is saved, so no S O S could be sent.", urgent = true)
            return
        }
        if (ContextCompat.checkSelfPermission(appContext, Manifest.permission.SEND_SMS)
            != PackageManager.PERMISSION_GRANTED
        ) {
            speech.speakText("S O S permission was not granted, so no message could be sent.", urgent = true)
            return
        }
        try {
            val smsManager = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                appContext.getSystemService(SmsManager::class.java)
            } else {
                @Suppress("DEPRECATION")
                SmsManager.getDefault()
            }
            smsManager?.sendTextMessage(number, null, messageBody, null, null)
            speech.speakText("S O S message sent.", urgent = true)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to send SOS SMS", e)
            speech.speakText("Sending the S O S message failed.", urgent = true)
        }
    }

    companion object {
        private const val TAG = "SosManager"
        private const val PREFS_NAME = "sightsync_settings"
        private const val KEY_CONTACT_NUMBER = "sos_contact_number"
        private const val COUNTDOWN_SECONDS = 10
    }
}
