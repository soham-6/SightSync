package com.sightsync.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.Image
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.util.Log
import android.view.Surface
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.NotYetAvailableException
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * Drives an ARCore Session to get per-frame camera images (fed into the existing YOLO
 * detector) plus the Depth API's per-pixel millimeter distance map, and now (Phases 4-7) fuses
 * each detection with its own distance, tracks objects across frames, decides which ones are
 * worth announcing, and speaks the result -- all off the GL thread.
 *
 * ARCore's SharedCamera API (the only way to let CameraX keep owning the camera alongside
 * ARCore) explicitly does not support the depth sensor, so when depth is available this
 * controller takes over camera ownership entirely via its own Session rather than coexisting
 * with the CameraX pipeline (see MainActivity for the fallback decision). A GLSurfaceView is
 * required -- ARCore needs a valid GL context and an external texture bound via
 * Session.setCameraTextureName() for Session.update() to work at all. onDrawFrame() also blits
 * that texture to the screen (a minimal version of ARCore samples' BackgroundRenderer) so
 * there's a live visual preview.
 *
 * Threading (Phase 7): onDrawFrame() runs on GLSurfaceView's own dedicated GL thread, which
 * redraws the background every frame regardless of how long detection takes. The actual
 * detection + depth fusion + tracking + spatial logic + speech -- a few hundred milliseconds of
 * work -- is handed off to a single dedicated background thread ([inferenceExecutor]) instead
 * of running inline on the GL thread, so the live preview never stalls waiting on it. A `busy`
 * flag (not a queue) means a new cycle is simply skipped if the previous one hasn't finished
 * yet -- the same "keep only the latest, drop the rest" principle Phase 1 established for
 * CameraX, applied here to the ARCore path's own camera+depth images.
 */
class ArCoreCameraController(
    private val context: Context,
    private val session: Session,
    private val detector: ObjectDetectorHelper,
    private val tracker: ObjectTracker,
    private val spatialLogic: SpatialLogicEngine,
    private val speech: SpeechManager,
    private val thermalManager: ThermalManager,
    private val settings: AppSettings,
    private val haptics: HapticFeedback,
    private val ocrHelper: OcrHelper,
    private val signageReader: SignageReader,
    private val onResult: (
        detections: List<ObjectDetectorHelper.Detection>,
        frameWidth: Int,
        frameHeight: Int,
        inferenceMs: Long,
        depthSummary: String
    ) -> Unit
) : GLSurfaceView.Renderer {

    private var textureId = 0
    private var lastTimestampNs = 0L
    private val imageRotationDegrees: Int = computeImageRotationDegrees(context)

    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private val busy = AtomicBoolean(false)
    private var lastInferenceAtMs = 0L

    // Automatic signage reading runs on its own, much slower cadence than object detection --
    // OCR is comparatively expensive, and signs don't need checking anywhere near as often as
    // objects do. ML Kit's own recognizer call is non-blocking (it schedules work on its own
    // internal thread and returns immediately), so `ocrBusy` just prevents firing a second
    // recognition request before the previous one's callback has returned.
    private val ocrBusy = AtomicBoolean(false)
    private var lastOcrAttemptAtMs = 0L

    /** The most recent frame successfully converted to a bitmap, kept for the on-demand OCR
     *  trigger (Phase 9) so it can read whatever the camera is currently looking at without
     *  needing its own separate capture path. Read from the UI thread, written from the
     *  inference thread -- `@Volatile` is enough here since it's a single reference swap, not a
     *  multi-step update. */
    @Volatile
    var lastBitmap: Bitmap? = null
        private set

    private var shaderProgram = 0
    private var positionAttrib = 0
    private var texCoordAttrib = 0
    private var textureUniform = 0

    // A full-screen quad in OpenGL normalized device coordinates; never changes.
    private val quadPositions: FloatBuffer = ByteBuffer.allocateDirect(8 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
            put(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f))
            rewind()
        }

    // Texture coords get overwritten every frame by Frame.transformCoordinates2d() below, since
    // the mapping from this quad to the camera texture depends on the display rotation/aspect
    // ratio ARCore is told about via setDisplayGeometry().
    private val quadTexCoords: FloatBuffer = ByteBuffer.allocateDirect(8 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()

    override fun onSurfaceCreated(gl: GL10?, eglConfig: EGLConfig?) {
        val textures = IntArray(1)
        GLES20.glGenTextures(1, textures, 0)
        textureId = textures[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureId)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        session.setCameraTextureName(textureId)

        shaderProgram = buildShaderProgram()
        positionAttrib = GLES20.glGetAttribLocation(shaderProgram, "a_Position")
        texCoordAttrib = GLES20.glGetAttribLocation(shaderProgram, "a_TexCoord")
        textureUniform = GLES20.glGetUniformLocation(shaderProgram, "u_Texture")
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        session.setDisplayGeometry(Surface.ROTATION_0, width, height)
    }

    private fun drawCameraBackground(frame: Frame) {
        if (shaderProgram == 0) return // Compile/link failed in onSurfaceCreated(); already logged.

        frame.transformCoordinates2d(
            Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES,
            quadPositions,
            Coordinates2d.TEXTURE_NORMALIZED,
            quadTexCoords
        )

        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDepthMask(false)
        GLES20.glUseProgram(shaderProgram)

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureId)
        GLES20.glUniform1i(textureUniform, 0)

        quadPositions.position(0)
        GLES20.glVertexAttribPointer(positionAttrib, 2, GLES20.GL_FLOAT, false, 0, quadPositions)
        GLES20.glEnableVertexAttribArray(positionAttrib)

        quadTexCoords.position(0)
        GLES20.glVertexAttribPointer(texCoordAttrib, 2, GLES20.GL_FLOAT, false, 0, quadTexCoords)
        GLES20.glEnableVertexAttribArray(texCoordAttrib)

        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

        GLES20.glDisableVertexAttribArray(positionAttrib)
        GLES20.glDisableVertexAttribArray(texCoordAttrib)
    }

    /** 0 if either shader failed to compile or the program failed to link -- callers must check
     *  for this rather than assume a program id of 0 is usable, which would otherwise render
     *  nothing (a silent black screen, the exact bug Phase 3 originally shipped with) with no
     *  indication in the log of why. */
    private fun buildShaderProgram(): Int {
        val vertexShader = compileShader(
            GLES20.GL_VERTEX_SHADER,
            """
            attribute vec4 a_Position;
            attribute vec2 a_TexCoord;
            varying vec2 v_TexCoord;
            void main() {
                gl_Position = a_Position;
                v_TexCoord = a_TexCoord;
            }
            """.trimIndent()
        )
        val fragmentShader = compileShader(
            GLES20.GL_FRAGMENT_SHADER,
            """
            #extension GL_OES_EGL_image_external : require
            precision mediump float;
            varying vec2 v_TexCoord;
            uniform samplerExternalOES u_Texture;
            void main() {
                gl_FragColor = texture2D(u_Texture, v_TexCoord);
            }
            """.trimIndent()
        )
        if (vertexShader == 0 || fragmentShader == 0) return 0

        val program = GLES20.glCreateProgram()
        GLES20.glAttachShader(program, vertexShader)
        GLES20.glAttachShader(program, fragmentShader)
        GLES20.glLinkProgram(program)

        val linkStatus = IntArray(1)
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, linkStatus, 0)
        if (linkStatus[0] == 0) {
            Log.e(TAG, "Shader program link failed: ${GLES20.glGetProgramInfoLog(program)}")
            GLES20.glDeleteProgram(program)
            return 0
        }
        return program
    }

    private fun compileShader(type: Int, source: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, source)
        GLES20.glCompileShader(shader)

        val compileStatus = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, compileStatus, 0)
        if (compileStatus[0] == 0) {
            Log.e(TAG, "Shader compile failed: ${GLES20.glGetShaderInfoLog(shader)}")
            GLES20.glDeleteShader(shader)
            return 0
        }
        return shader
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)

        val frame: Frame = try {
            session.update()
        } catch (e: CameraNotAvailableException) {
            Log.e(TAG, "Camera not available in ARCore session", e)
            return
        }

        // Always redraw the live preview, regardless of whether a new inference cycle is due --
        // this is the whole point of running inference on its own thread: the picture on screen
        // never waits on it.
        drawCameraBackground(frame)

        val timestampNs = frame.timestamp
        if (timestampNs == lastTimestampNs) return
        lastTimestampNs = timestampNs

        val nowMs = System.currentTimeMillis()
        if (busy.get() || nowMs - lastInferenceAtMs < thermalManager.recommendedIntervalMs()) return

        // Camera/depth images must be acquired here, on the GL thread, right after
        // session.update() -- they're tied to this specific Frame. They're closed on the
        // background thread once processing finishes, not here.
        val cameraImage = try {
            frame.acquireCameraImage()
        } catch (e: NotYetAvailableException) {
            return // Normal on the first few frames while ARCore is still warming up.
        } catch (e: Exception) {
            Log.e(TAG, "Failed to acquire camera image", e)
            return
        }
        val depthImage = try {
            frame.acquireDepthImage16Bits()
        } catch (e: Exception) {
            null // Depth not yet available this frame; detection can still proceed without it.
        }

        busy.set(true)
        lastInferenceAtMs = nowMs
        inferenceExecutor.execute {
            try {
                processFrame(cameraImage, depthImage)
            } finally {
                cameraImage.close()
                depthImage?.close()
                busy.set(false)
            }
        }
    }

    /** Runs entirely on [inferenceExecutor], off both the UI thread and the GL thread: convert
     *  to bitmap, detect, fuse each detection with its own distance from the depth image, track
     *  objects across cycles, decide which to announce, and speak them.
     *
     *  The whole body is one try/catch: an uncaught exception on a background thread's own
     *  Runnable doesn't just skip this frame, it kills the entire app (Thread's default uncaught
     *  exception handler terminates the process) -- tracking, spatial logic and speech weren't
     *  covered by the narrower try/catch this method originally had around detection alone, so a
     *  single bad cycle anywhere in that chain could have taken the whole app down with it. */
    private fun processFrame(cameraImage: Image, depthImage: Image?) {
        try {
            val depthSummary = depthImage?.let { summarizeDepthImage(it) } ?: "depth n/a"

            val t0 = System.nanoTime()
            var resultDetections: List<ObjectDetectorHelper.Detection> = emptyList()
            var frameWidth = 0
            var frameHeight = 0
            try {
                val bitmap = imageToBitmap(cameraImage, imageRotationDegrees)
                // Rotation is already baked into `bitmap` above, so its own width/height -- not
                // cameraImage's pre-rotation ones -- are the coordinate space detection boxes
                // actually come back in.
                frameWidth = bitmap.width
                frameHeight = bitmap.height
                lastBitmap = bitmap
                resultDetections = detector.detect(bitmap, 0)
                maybeRunAutomaticOcr(bitmap)
            } catch (e: Exception) {
                Log.e(TAG, "Detection failed for this ARCore frame", e)
            }
            val inferenceMs = (System.nanoTime() - t0) / 1_000_000

            val fused = resultDetections.map { detection ->
                val distance = depthImage?.let {
                    DistanceFusion.medianDistanceMeters(it, detection.box, frameWidth, frameHeight)
                }
                val zone = DistanceFusion.computeZone(detection.box, frameWidth)
                FusedDetection(detection.classId, detection.label, detection.confidence, detection.box, distance, zone)
            }
            val tracks = tracker.update(fused)
            if (!settings.mutedAlerts) {
                val alerts = spatialLogic.decide(tracks, System.currentTimeMillis())
                alerts.forEach {
                    Log.i(TAG, "ALERT: ${it.label} ${it.zone} ${it.distanceMeters}m urgent=${it.urgent}")
                    speech.speak(it)
                    if (it.urgent) haptics.urgentPulse()
                }
            }

            onResult(resultDetections, frameWidth, frameHeight, inferenceMs, depthSummary)
        } catch (e: Exception) {
            Log.e(TAG, "Unexpected error processing an ARCore frame; skipping this cycle", e)
        }
    }

    /** Automatic signage reading: fires ML Kit recognition on the current frame at most once
     *  every [OCR_INTERVAL_MS], independent of (and much less often than) the object-detection
     *  rate above. The recognize() call itself returns immediately -- the real OCR work happens
     *  on ML Kit's own thread -- so this adds negligible cost to the inference cycle it's called
     *  from; [ocrBusy] just stops a second request going out before the previous one's callback
     *  (which runs on the main thread) has cleared it. */
    private fun maybeRunAutomaticOcr(bitmap: Bitmap) {
        val nowMs = System.currentTimeMillis()
        if (ocrBusy.get() || nowMs - lastOcrAttemptAtMs < OCR_INTERVAL_MS) return
        lastOcrAttemptAtMs = nowMs
        ocrBusy.set(true)
        ocrHelper.recognize(
            bitmap,
            onResult = { text -> ocrBusy.set(false); signageReader.checkText(text) },
            onError = { ocrBusy.set(false) }
        )
    }

    private fun summarizeDepthImage(depthImage: Image): String {
        val plane = depthImage.planes[0]
        val buffer = plane.buffer.order(ByteOrder.nativeOrder())
        val width = depthImage.width
        val height = depthImage.height
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride

        var sum = 0L
        var count = 0
        var min = Int.MAX_VALUE
        var max = 0

        val centerIndex = (height / 2) * rowStride + (width / 2) * pixelStride
        val centerMm = buffer.getShort(centerIndex).toInt() and 0xFFFF

        var y = 0
        while (y < height) {
            var x = 0
            while (x < width) {
                val index = y * rowStride + x * pixelStride
                val mm = buffer.getShort(index).toInt() and 0xFFFF
                if (mm > 0) {
                    sum += mm
                    count++
                    if (mm < min) min = mm
                    if (mm > max) max = mm
                }
                x += 4
            }
            y += 4
        }

        return if (count == 0) {
            "depth: no valid pixels (${width}x${height})"
        } else {
            "depth: center=${centerMm}mm avg=${sum / count}mm min=${min}mm max=${max}mm (${width}x${height})"
        }
    }

    private fun imageToBitmap(image: Image, rotationDegrees: Int): Bitmap {
        val nv21 = yuv420888ToNv21(image)
        val yuvImage = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
        val out = ByteArrayOutputStream()
        yuvImage.compressToJpeg(Rect(0, 0, image.width, image.height), 90, out)
        val bytes = out.toByteArray()
        val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        return if (rotationDegrees != 0) {
            val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
            Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        } else {
            bitmap
        }
    }

    private fun yuv420888ToNv21(image: Image): ByteArray {
        val width = image.width
        val height = image.height
        val nv21 = ByteArray(width * height + 2 * (width / 2) * (height / 2))

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        var pos = 0
        val yBuffer = yPlane.buffer
        val yRowStride = yPlane.rowStride
        val yPixelStride = yPlane.pixelStride
        for (row in 0 until height) {
            if (yPixelStride == 1) {
                yBuffer.position(row * yRowStride)
                yBuffer.get(nv21, pos, width)
                pos += width
            } else {
                val rowStart = row * yRowStride
                for (col in 0 until width) {
                    nv21[pos++] = yBuffer.get(rowStart + col * yPixelStride)
                }
            }
        }

        val uBuffer = uPlane.buffer
        val vBuffer = vPlane.buffer
        val uRowStride = uPlane.rowStride
        val uPixelStride = uPlane.pixelStride
        val vRowStride = vPlane.rowStride
        val vPixelStride = vPlane.pixelStride
        val chromaWidth = width / 2
        val chromaHeight = height / 2
        for (row in 0 until chromaHeight) {
            val vRowStart = row * vRowStride
            val uRowStart = row * uRowStride
            for (col in 0 until chromaWidth) {
                nv21[pos++] = vBuffer.get(vRowStart + col * vPixelStride)
                nv21[pos++] = uBuffer.get(uRowStart + col * uPixelStride)
            }
        }
        return nv21
    }

    /** Called from MainActivity.onDestroy(); the GL thread's own resources are reclaimed by
     *  the system when the GLSurfaceView goes away, but this executor is ours and outlives it
     *  otherwise. */
    fun shutdown() {
        inferenceExecutor.shutdown()
    }

    companion object {
        private const val TAG = "ArCoreCameraController"
        private const val OCR_INTERVAL_MS = 2_500L

        private fun computeImageRotationDegrees(context: Context): Int {
            return try {
                val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
                val cameraId = cameraManager.cameraIdList.firstOrNull { id ->
                    cameraManager.getCameraCharacteristics(id)
                        .get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
                } ?: cameraManager.cameraIdList.firstOrNull() ?: return 90

                val sensorOrientation = cameraManager.getCameraCharacteristics(cameraId)
                    .get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90

                // MainActivity is portrait-locked (see AndroidManifest), so device rotation
                // is always Surface.ROTATION_0 here -- this reduces to the sensor
                // orientation itself, matching the rotationDegrees CameraX reported in
                // Phase 1/2 for the same physical camera.
                sensorOrientation
            } catch (e: Exception) {
                Log.w(TAG, "Could not determine camera sensor orientation, defaulting to 90", e)
                90
            }
        }
    }
}
