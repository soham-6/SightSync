package com.sightsync.app

/**
 * Matches each new cycle's [FusedDetection]s against the objects already being followed, so the
 * same real-world chair is recognised as "the same one" across frames rather than a brand-new
 * detection every cycle. This identity is what the spatial logic engine needs for confirmation
 * (seen consistently, not a one-frame fluke) and cooldown (don't re-announce too soon).
 *
 * Matching rule: same class, and more than 30% box overlap (IoU) with the previous cycle's box
 * for that track -- the same threshold used by the detector's own NMS, reused here for
 * consistency. Objects unmatched for more than [maxMissedCycles] cycles are dropped (they've
 * left the frame).
 */
class ObjectTracker(
    private val iouMatchThreshold: Float = 0.3f,
    private val maxMissedCycles: Int = 5
) {
    // `update()` runs on whichever camera pipeline's single background thread is active;
    // `currentTracks()` is called from the UI thread by the "Describe surroundings" button.
    // Both touch the same mutable list, so both synchronize on it rather than risk a
    // ConcurrentModificationException from reading mid-mutation.
    private val tracks = mutableListOf<TrackedObject>()
    private var nextId = 1L

    /** Call once per inference cycle with this cycle's fused detections. Returns the full set of
     *  currently-tracked objects (including ones not seen this cycle but not yet aged out). */
    fun update(detections: List<FusedDetection>): List<TrackedObject> = synchronized(tracks) {
        val matchedTrackIds = mutableSetOf<Long>()

        for (detection in detections) {
            val best = tracks
                .filter { it.classId == detection.classId && it.id !in matchedTrackIds }
                .maxByOrNull { iou(it.box, detection.box) }
            val bestIou = best?.let { iou(it.box, detection.box) } ?: 0f

            if (best != null && bestIou > iouMatchThreshold) {
                best.recordSeen(detection)
                matchedTrackIds += best.id
            } else {
                val fresh = TrackedObject(
                    id = nextId++,
                    classId = detection.classId,
                    label = detection.label,
                    box = detection.box,
                    confidence = detection.confidence,
                    distanceMeters = detection.distanceMeters,
                    zone = detection.zone
                )
                fresh.recordSeen(detection)
                tracks.add(fresh)
                matchedTrackIds += fresh.id
            }
        }

        val iterator = tracks.iterator()
        while (iterator.hasNext()) {
            val track = iterator.next()
            if (track.id !in matchedTrackIds) {
                track.recordMissed()
                if (track.missedCycles > maxMissedCycles) iterator.remove()
            }
        }

        return tracks.toList()
    }

    /** A snapshot of whatever is currently tracked, without waiting for or requiring a new
     *  detection cycle -- what the "Describe surroundings" on-demand feature reads from. */
    fun currentTracks(): List<TrackedObject> = synchronized(tracks) { tracks.toList() }
}
