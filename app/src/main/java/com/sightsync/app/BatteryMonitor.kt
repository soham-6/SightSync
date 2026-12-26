package com.sightsync.app

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter

/**
 * Speaks a one-time warning when the phone's battery gets low (Android's own ACTION_BATTERY_LOW
 * broadcast, roughly 15%, matching the project synopsis's "low-battery voice warning at 15%").
 * A phone that dies mid-walk is a real safety concern for someone relying on it to describe
 * their surroundings, so this is worth a clear spoken warning rather than just a status-bar icon
 * a blind user can't see.
 */
class BatteryMonitor(private val context: Context, private val speech: SpeechManager) {

    private var registered = false

    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action == Intent.ACTION_BATTERY_LOW) {
                speech.speakText("Battery is low. Consider charging your phone soon.", urgent = true)
            }
        }
    }

    fun start() {
        if (registered) return
        context.registerReceiver(receiver, IntentFilter(Intent.ACTION_BATTERY_LOW))
        registered = true
    }

    fun stop() {
        if (!registered) return
        context.unregisterReceiver(receiver)
        registered = false
    }
}
