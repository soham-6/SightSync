package com.sightsync.app

import android.graphics.RectF

/** Rough horizontal direction of an object relative to the camera, used for spoken alerts
 *  ("chair, left, 1.5 metres"). Computed from where the detection box's centre sits across the
 *  frame's width -- the left/right outer thirds vs. the middle third. */
enum class Zone { LEFT, AHEAD, RIGHT }

/** One detection plus everything Phase 4 (sensor fusion) adds to it: a real-world distance
 *  (null when no depth source is available, e.g. the CameraX fallback pipeline) and a zone. */
data class FusedDetection(
    val classId: Int,
    val label: String,
    val confidence: Float,
    val box: RectF,
    val distanceMeters: Float?,
    val zone: Zone
)

/**
 * A single real-world object SightSync is currently following across frames, not just a single
 * frame's detection. Matched frame-to-frame by [ObjectTracker] so the spatial logic engine can
 * ask "have I seen this same chair consistently?" and "did I already announce this one
 * recently?" instead of treating every frame's detections as brand new objects.
 */
class TrackedObject(
    val id: Long,
    var classId: Int,
    var label: String,
    var box: RectF,
    var confidence: Float,
    var distanceMeters: Float?,
    var zone: Zone
) {
    /** Up to the last 5 cycles, true = seen, false = missed. Oldest at the front. Used for the
     *  "confirmed in at least 3 of the last 5 cycles" rule, which filters out single-frame
     *  false-positive detections. */
    val history: ArrayDeque<Boolean> = ArrayDeque()

    /** Cycles in a row this object has gone unmatched; once this passes a threshold the tracker
     *  forgets the object entirely (it has left the frame). */
    var missedCycles: Int = 0

    /** Wall-clock time (System.currentTimeMillis()) this object was last actually spoken aloud,
     *  or 0 if never. Drives the cooldown rule. */
    var lastAnnouncedAtMs: Long = 0L

    /** The distance that was true at the moment of the last announcement, so the "closing in"
     *  rule (re-announce early if the object has come notably closer) has something to compare
     *  against. */
    var lastAnnouncedDistanceMeters: Float? = null

    fun recordSeen(fresh: FusedDetection) {
        box = fresh.box
        confidence = fresh.confidence
        distanceMeters = fresh.distanceMeters
        zone = fresh.zone
        missedCycles = 0
        pushHistory(true)
    }

    fun recordMissed() {
        missedCycles++
        pushHistory(false)
    }

    private fun pushHistory(seen: Boolean) {
        history.addLast(seen)
        while (history.size > HISTORY_LENGTH) history.removeFirst()
    }

    companion object {
        const val HISTORY_LENGTH = 5
    }
}
