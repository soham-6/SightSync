package com.sightsync.app

import android.graphics.RectF
import android.media.Image
import java.nio.ByteOrder

/**
 * Turns a raw detection box plus ARCore's depth image into the two numbers a person actually
 * cares about: how far away it is, and which direction it's in. This is "Phase 4: sensor
 * fusion" -- Phase 3 only ever produced a whole-frame depth summary; this is what links a
 * specific distance to a specific detected object.
 */
object DistanceFusion {

    /** Left/ahead/right from where the box's centre sits across the frame's width: the left and
     *  right outer thirds vs. the middle third. [frameWidth] must be in the same pixel space as
     *  [box] (the already-rotated, upright frame the detector actually ran on). */
    fun computeZone(box: RectF, frameWidth: Int): Zone {
        if (frameWidth <= 0) return Zone.AHEAD
        val centerX = (box.left + box.right) / 2f
        val fraction = centerX / frameWidth
        return when {
            fraction < 1f / 3f -> Zone.LEFT
            fraction > 2f / 3f -> Zone.RIGHT
            else -> Zone.AHEAD
        }
    }

    /**
     * Median depth, in metres, of the valid pixels inside the central 50% of [box], with [box]
     * given in [frameWidth]x[frameHeight] pixel space (the detector's own frame, not the depth
     * image's -- they're different resolutions, so the box is first mapped across via
     * normalized 0..1 coordinates). Returns null if the depth image has no valid readings in
     * that region (e.g. a plain, featureless wall, or ARCore still warming up).
     */
    fun medianDistanceMeters(
        depthImage: Image,
        box: RectF,
        frameWidth: Int,
        frameHeight: Int
    ): Float? {
        if (frameWidth <= 0 || frameHeight <= 0) return null

        val plane = depthImage.planes[0]
        val buffer = plane.buffer.order(ByteOrder.nativeOrder())
        val depthWidth = depthImage.width
        val depthHeight = depthImage.height
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride

        // Shrink the box to its central 50% (25% in from each edge) before mapping it into
        // depth-image coordinates -- keeps the sample away from the box's edges, where
        // background pixels behind/beside the object are most likely to leak in.
        val boxWidth = box.right - box.left
        val boxHeight = box.bottom - box.top
        val left = box.left + boxWidth * 0.25f
        val right = box.right - boxWidth * 0.25f
        val top = box.top + boxHeight * 0.25f
        val bottom = box.bottom - boxHeight * 0.25f

        val depthLeft = ((left / frameWidth) * depthWidth).toInt().coerceIn(0, depthWidth - 1)
        val depthRight = ((right / frameWidth) * depthWidth).toInt().coerceIn(0, depthWidth - 1)
        val depthTop = ((top / frameHeight) * depthHeight).toInt().coerceIn(0, depthHeight - 1)
        val depthBottom = ((bottom / frameHeight) * depthHeight).toInt().coerceIn(0, depthHeight - 1)
        if (depthRight < depthLeft || depthBottom < depthTop) return null

        val values = mutableListOf<Int>()
        for (y in depthTop..depthBottom) {
            for (x in depthLeft..depthRight) {
                val index = y * rowStride + x * pixelStride
                val mm = buffer.getShort(index).toInt() and 0xFFFF
                if (mm > 0) values.add(mm) // 0 = "no valid depth estimate at this pixel"
            }
        }
        if (values.isEmpty()) return null

        values.sort()
        val medianMm = values[values.size / 2]
        return medianMm / 1000f
    }
}
