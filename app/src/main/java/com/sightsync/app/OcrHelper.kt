package com.sightsync.app

import android.graphics.Bitmap
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions

/**
 * Phase 9 stretch goal: on-device text recognition (signage reading), using Google's ML Kit
 * text recognizer. Recognition itself always runs on the phone -- no image or recognized text
 * is ever sent anywhere. One honest caveat: this is ML Kit's unbundled variant, which fetches
 * its small recognition model via Google Play Services the first time it's used, needing a
 * brief connection at that point only; every recognition after that runs fully offline.
 *
 * The full target design reads text specifically above a detected door; that needs a "door"
 * class the current COCO-80 model doesn't have (see the implementation document's honest
 * status section), so for now this is wired to a manual on-screen trigger that reads whatever
 * the camera is currently looking at.
 */
class OcrHelper {

    private val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    fun recognize(bitmap: Bitmap, onResult: (String) -> Unit, onError: (Exception) -> Unit) {
        val image = InputImage.fromBitmap(bitmap, 0)
        recognizer.process(image)
            .addOnSuccessListener { visionText -> onResult(visionText.text) }
            .addOnFailureListener { e -> onError(e) }
    }

    fun close() {
        recognizer.close()
    }
}
