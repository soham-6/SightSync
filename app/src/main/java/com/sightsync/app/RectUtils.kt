package com.sightsync.app

import android.graphics.RectF
import kotlin.math.max
import kotlin.math.min

/** Intersection-over-union of two boxes, shared by NMS (ObjectDetectorHelper) and
 *  frame-to-frame matching (ObjectTracker) -- same formula, one implementation. */
fun iou(a: RectF, b: RectF): Float {
    val interLeft = max(a.left, b.left)
    val interTop = max(a.top, b.top)
    val interRight = min(a.right, b.right)
    val interBottom = min(a.bottom, b.bottom)
    val interArea = max(0f, interRight - interLeft) * max(0f, interBottom - interTop)
    val aArea = (a.right - a.left) * (a.bottom - a.top)
    val bArea = (b.right - b.left) * (b.bottom - b.top)
    val union = aArea + bArea - interArea
    return if (union <= 0f) 0f else interArea / union
}
