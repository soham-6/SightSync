package com.sightsync.app

/** One decided "yes, say something about this" result, already carrying everything
 *  [SpeechManager] needs to build and speak a phrase. */
data class Alert(
    val label: String,
    val zone: Zone,
    val distanceMeters: Float?,
    val urgent: Boolean
)

/**
 * Phase 5: turns a list of tracked, distance-aware objects into a short list of alerts actually
 * worth speaking aloud. Three rules, applied in order, each one a direct, deliberate answer to
 * a known failure mode of a vision-only system:
 *
 * 1. Confirmation -- an object must have been seen in at least [confirmationMinSeen] of its
 *    last [TrackedObject.HISTORY_LENGTH] cycles. Throws out single-frame false detections.
 * 2. Trigger distance -- only objects within range matter; range defaults to
 *    [defaultTriggerDistanceM] but can be overridden per class label in
 *    [perClassTriggerDistanceM] (for a future hazard class that should be called out from
 *    further away). An object with no known distance (the CameraX fallback pipeline, with no
 *    depth source at all) is treated as "in range" once confirmed, since there's nothing to
 *    compare against.
 * 3. Cooldown -- the same object isn't re-announced for [cooldownMs], unless it has closed the
 *    distance by at least [closerByMetersToReannounce] since the last announcement (it's
 *    visibly getting closer, which is worth a fresh warning even mid-cooldown).
 *
 * Whatever survives all three is sorted nearest-first and capped to [maxAlertsPerCycle], so a
 * cluttered scene produces at most a couple of spoken alerts per cycle, not a wall of noise.
 */
class SpatialLogicEngine(
    @Volatile var defaultTriggerDistanceM: Float = AppSettings.DEFAULT_TRIGGER_DISTANCE_M,
    private val perClassTriggerDistanceM: Map<String, Float> = emptyMap(),
    private val confirmationMinSeen: Int = 3,
    private val cooldownMs: Long = 4_000L,
    private val closerByMetersToReannounce: Float = 0.5f,
    private val maxAlertsPerCycle: Int = 2,
    private val urgentDistanceM: Float = 0.75f
) {
    fun decide(tracks: List<TrackedObject>, nowMs: Long): List<Alert> {
        val candidates = tracks.filter { track ->
            val seenCount = track.history.count { it }
            if (seenCount < confirmationMinSeen) return@filter false

            val triggerDistance = perClassTriggerDistanceM[track.label] ?: defaultTriggerDistanceM
            val distance = track.distanceMeters
            if (distance != null && distance > triggerDistance) return@filter false

            if (track.lastAnnouncedAtMs != 0L) {
                val sinceLastAnnounced = nowMs - track.lastAnnouncedAtMs
                if (sinceLastAnnounced < cooldownMs) {
                    val lastDistance = track.lastAnnouncedDistanceMeters
                    val closingIn = distance != null && lastDistance != null &&
                        (lastDistance - distance) >= closerByMetersToReannounce
                    if (!closingIn) return@filter false
                }
            }
            true
        }

        val chosen = candidates
            .sortedBy { it.distanceMeters ?: Float.MAX_VALUE }
            .take(maxAlertsPerCycle)

        return chosen.map { track ->
            track.lastAnnouncedAtMs = nowMs
            track.lastAnnouncedDistanceMeters = track.distanceMeters
            Alert(
                label = track.label,
                zone = track.zone,
                distanceMeters = track.distanceMeters,
                urgent = (track.distanceMeters ?: Float.MAX_VALUE) <= urgentDistanceM
            )
        }
    }

    /**
     * The "describe surroundings" on-demand feature: every currently-confirmed object, nearest
     * first, regardless of trigger distance or cooldown -- unlike [decide], this is a direct,
     * one-time request from the user asking "what's around me right now", not an automatic
     * proximity warning, so none of the automatic-alert filtering applies.
     */
    fun describeAll(tracks: List<TrackedObject>): List<Alert> {
        return tracks
            .filter { it.history.count { seen -> seen } >= confirmationMinSeen }
            .sortedBy { it.distanceMeters ?: Float.MAX_VALUE }
            .map { track ->
                Alert(
                    label = track.label,
                    zone = track.zone,
                    distanceMeters = track.distanceMeters,
                    urgent = false
                )
            }
    }
}
