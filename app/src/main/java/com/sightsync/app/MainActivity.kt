package com.sightsync.app

import android.Manifest
import android.app.AlertDialog
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.util.Size
import android.view.View
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Session
import com.google.ar.core.exceptions.UnavailableApkTooOldException
import com.google.ar.core.exceptions.UnavailableDeviceNotCompatibleException
import com.google.ar.core.exceptions.UnavailableSdkTooOldException
import com.google.ar.core.exceptions.UnavailableUserDeclinedInstallationException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var arGlSurfaceView: GLSurfaceView
    private lateinit var overlayView: DetectionOverlayView
    private lateinit var statusText: TextView
    private lateinit var controlPanel: View
    private lateinit var muteButton: Button
    private lateinit var describeButton: Button
    private lateinit var readTextButton: Button
    private lateinit var settingsButton: Button
    private lateinit var sosContactEditText: EditText
    private lateinit var saveSosContactButton: Button
    private lateinit var sendSosButton: Button
    private lateinit var cancelSosButton: Button

    private lateinit var cameraExecutor: ExecutorService
    private lateinit var detector: ObjectDetectorHelper

    // Shared across whichever camera pipeline is active (only one runs at a time).
    private lateinit var tracker: ObjectTracker
    private lateinit var spatialLogic: SpatialLogicEngine
    private lateinit var speech: SpeechManager
    private lateinit var thermalManager: ThermalManager
    private lateinit var appSettings: AppSettings
    private lateinit var haptics: HapticFeedback

    // Stretch / wellbeing features.
    private lateinit var ocrHelper: OcrHelper
    private lateinit var signageReader: SignageReader
    private lateinit var fallDetector: FallDetector
    private lateinit var sosManager: SosManager
    private lateinit var batteryMonitor: BatteryMonitor
    private val uiHandler = Handler(Looper.getMainLooper())

    private var arCoreSession: Session? = null
    private var arCoreController: ArCoreCameraController? = null
    private var frameAnalyzer: FrameAnalyzer? = null
    private var usingArCore = false
    private var cameraPipelineStarted = false
    private var arCoreInstallRequested = false

    private val requestPermissionsLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { results ->
            // Nothing to do here on grant: onResume() runs right after this callback returns
            // and will start the pipeline. Starting it from both places would race -- if ARCore
            // isn't installed yet, the INSTALL_REQUESTED branch doesn't set cameraPipelineStarted
            // (Play Store takes over the screen), so a second concurrent call here would re-enter
            // tryStartArCore() before the user ever saw ARCore's own install prompt.
            if (results[Manifest.permission.CAMERA] == false) {
                Toast.makeText(this, "Camera permission is required", Toast.LENGTH_LONG).show()
            }
            // A denied SEND_SMS isn't fatal here: SosManager checks the permission itself at the
            // moment it actually tries to send, and speaks an explanation instead of crashing.
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        previewView = findViewById(R.id.previewView)
        arGlSurfaceView = findViewById(R.id.arGlSurfaceView)
        overlayView = findViewById(R.id.detectionOverlay)
        statusText = findViewById(R.id.statusText)
        controlPanel = findViewById(R.id.controlPanel)
        muteButton = findViewById(R.id.muteButton)
        describeButton = findViewById(R.id.describeButton)
        readTextButton = findViewById(R.id.readTextButton)
        settingsButton = findViewById(R.id.settingsButton)
        sosContactEditText = findViewById(R.id.sosContactEditText)
        saveSosContactButton = findViewById(R.id.saveSosContactButton)
        sendSosButton = findViewById(R.id.sendSosButton)
        cancelSosButton = findViewById(R.id.cancelSosButton)

        cameraExecutor = Executors.newSingleThreadExecutor()
        detector = ObjectDetectorHelper(this)

        appSettings = AppSettings(this)
        tracker = ObjectTracker()
        spatialLogic = SpatialLogicEngine(defaultTriggerDistanceM = appSettings.triggerDistanceMeters)
        speech = SpeechManager(this).apply { setSpeechRate(appSettings.speechRate) }
        thermalManager = ThermalManager(this)
        haptics = HapticFeedback(this, appSettings)

        ocrHelper = OcrHelper()
        signageReader = SignageReader(speech)
        sosManager = SosManager(this, speech)
        fallDetector = FallDetector(this) { onFallDetected() }
        batteryMonitor = BatteryMonitor(this, speech)

        sosContactEditText.setText(sosManager.getContactNumber() ?: "")
        updateMuteButtonLabel()
        muteButton.setOnClickListener { toggleMute() }
        describeButton.setOnClickListener { describeSurroundings() }
        readTextButton.setOnClickListener { triggerOcr() }
        settingsButton.setOnClickListener { showSettingsDialog() }
        saveSosContactButton.setOnClickListener {
            sosManager.setContactNumber(sosContactEditText.text.toString().trim())
            Toast.makeText(this, "Emergency contact saved", Toast.LENGTH_SHORT).show()
        }
        sendSosButton.setOnClickListener {
            showCancelSosButtonTemporarily()
            sosManager.triggerManualSos()
        }
        cancelSosButton.setOnClickListener {
            sosManager.cancel()
            cancelSosButton.visibility = View.GONE
        }

        arGlSurfaceView.setEGLContextClientVersion(2)
        arGlSurfaceView.preserveEGLContextOnPause = true

        applyEdgeToEdgeInsets()

        val missingPermissions = listOf(Manifest.permission.CAMERA, Manifest.permission.SEND_SMS)
            .filter { ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED }
        if (missingPermissions.isNotEmpty()) {
            requestPermissionsLauncher.launch(missingPermissions.toTypedArray())
        }
        // If camera permission is already granted, onResume() (always called right after
        // onCreate()) starts the pipeline -- see the comment on requestPermissionsLauncher for
        // why this isn't also triggered from here.
    }

    /**
     * Apps targeting Android 15 (API 35, which this one does) get edge-to-edge display forced
     * on by the system: content draws behind the status bar and navigation/gesture bar by
     * default, with no way to opt back out. On the Nothing Phone 4a this meant the status text
     * banner sat partly behind the status bar icons, and the bottom of the control panel sat
     * partly behind the gesture bar. The fix is to read the actual system bar insets and pad
     * just those two views by that amount (on top of their own existing padding, captured once
     * here before any insets are applied) -- the camera preview and detection overlay are left
     * alone and stay genuinely edge-to-edge, which is the correct look for a full-screen
     * viewfinder.
     */
    private fun applyEdgeToEdgeInsets() {
        val statusBasePaddingTop = statusText.paddingTop
        ViewCompat.setOnApplyWindowInsetsListener(statusText) { view, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(view.paddingLeft, systemBars.top + statusBasePaddingTop, view.paddingRight, view.paddingBottom)
            insets
        }

        val panelBasePaddingBottom = controlPanel.paddingBottom
        ViewCompat.setOnApplyWindowInsetsListener(controlPanel) { view, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(view.paddingLeft, view.paddingTop, view.paddingRight, systemBars.bottom + panelBasePaddingBottom)
            insets
        }
    }

    private fun toggleMute() {
        appSettings.mutedAlerts = !appSettings.mutedAlerts
        updateMuteButtonLabel()
        updateStatusText()
        speech.speakText(if (appSettings.mutedAlerts) "Alerts muted." else "Alerts unmuted.", urgent = true)
    }

    private fun updateMuteButtonLabel() {
        muteButton.text = getString(
            if (appSettings.mutedAlerts) R.string.mute_button_unmute else R.string.mute_button_mute
        )
    }

    private fun updateStatusText() {
        val base = getString(if (usingArCore) R.string.status_depth_active else R.string.status_camera_only)
        statusText.text = if (appSettings.mutedAlerts) base + getString(R.string.status_muted_suffix) else base
    }

    /** On-demand "what's around me right now" -- every currently-confirmed object, not subject
     *  to the automatic alerts' trigger-distance or cooldown filtering, since this is a direct,
     *  one-time request rather than a proximity warning. Always speaks, even while alerts are
     *  muted -- muting silences the automatic stream, not an explicit request like this one. */
    private fun describeSurroundings() {
        val tracks = tracker.currentTracks()
        val alerts = spatialLogic.describeAll(tracks)
        if (alerts.isEmpty()) {
            speech.speakText("Nothing recognisable nearby right now.", urgent = true)
            return
        }
        val phrases = alerts.joinToString(". ") { alert ->
            val zoneWord = when (alert.zone) {
                Zone.LEFT -> "left"
                Zone.AHEAD -> "ahead"
                Zone.RIGHT -> "right"
            }
            val distance = alert.distanceMeters
            if (distance != null) "${alert.label}, $zoneWord, ${"%.1f".format(distance)} metres"
            else "${alert.label}, $zoneWord"
        }
        speech.speakText(phrases, urgent = true)
    }

    private fun showSettingsDialog() {
        val context = this
        val density = resources.displayMetrics.density
        fun dp(value: Int) = (value * density).toInt()

        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(16), dp(24), dp(16))
        }

        val distanceLabel = TextView(context).apply {
            text = "${getString(R.string.settings_trigger_distance_label)}: " +
                "${"%.1f".format(appSettings.triggerDistanceMeters)} m"
        }
        container.addView(distanceLabel)
        val distanceSeekBar = SeekBar(context).apply {
            max = ((AppSettings.MAX_TRIGGER_DISTANCE_M - AppSettings.MIN_TRIGGER_DISTANCE_M) * 10).toInt()
            progress = ((appSettings.triggerDistanceMeters - AppSettings.MIN_TRIGGER_DISTANCE_M) * 10).toInt()
            contentDescription = context.getString(R.string.settings_trigger_distance_label)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                    val meters = AppSettings.MIN_TRIGGER_DISTANCE_M + progress / 10f
                    distanceLabel.text = "${getString(R.string.settings_trigger_distance_label)}: " +
                        "${"%.1f".format(meters)} m"
                }
                override fun onStartTrackingTouch(seekBar: SeekBar?) {}
                override fun onStopTrackingTouch(seekBar: SeekBar?) {}
            })
        }
        container.addView(distanceSeekBar)

        val rateLabel = TextView(context).apply {
            text = "${getString(R.string.settings_speech_rate_label)}: ${"%.1f".format(appSettings.speechRate)}x"
            setPadding(0, dp(16), 0, 0)
        }
        container.addView(rateLabel)
        val rateSeekBar = SeekBar(context).apply {
            max = 15 // 0.5x .. 2.0x in steps of 0.1
            progress = ((appSettings.speechRate - 0.5f) * 10).toInt().coerceIn(0, 15)
            contentDescription = context.getString(R.string.settings_speech_rate_label)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                    val rate = 0.5f + progress / 10f
                    rateLabel.text = "${getString(R.string.settings_speech_rate_label)}: ${"%.1f".format(rate)}x"
                }
                override fun onStartTrackingTouch(seekBar: SeekBar?) {}
                override fun onStopTrackingTouch(seekBar: SeekBar?) {}
            })
        }
        container.addView(rateSeekBar)

        val hapticCheckBox = CheckBox(context).apply {
            text = getString(R.string.settings_haptic_label)
            isChecked = appSettings.hapticEnabled
            setPadding(0, dp(16), 0, 0)
        }
        container.addView(hapticCheckBox)

        AlertDialog.Builder(context)
            .setTitle(R.string.settings_title)
            .setView(container)
            .setPositiveButton(R.string.settings_close_button) { _, _ ->
                val newDistance = AppSettings.MIN_TRIGGER_DISTANCE_M + distanceSeekBar.progress / 10f
                val newRate = 0.5f + rateSeekBar.progress / 10f
                appSettings.triggerDistanceMeters = newDistance
                appSettings.speechRate = newRate
                appSettings.hapticEnabled = hapticCheckBox.isChecked
                spatialLogic.defaultTriggerDistanceM = newDistance
                speech.setSpeechRate(newRate)
                speech.speakText("Settings saved.", urgent = true)
            }
            .show()
    }

    private fun onFallDetected() {
        showCancelSosButtonTemporarily()
        haptics.fallPattern()
        sosManager.triggerFallSos()
    }

    /** Shared between the automatic fall-detected path and the manual "Send SOS" button: show
     *  the cancel control while the countdown runs, and hide it again once the countdown window
     *  has definitely passed, in case the SOS already fired (or was cancelled some other way)
     *  without an explicit callback wired back to the UI. */
    private fun showCancelSosButtonTemporarily() {
        uiHandler.post {
            cancelSosButton.visibility = View.VISIBLE
            uiHandler.postDelayed({ cancelSosButton.visibility = View.GONE }, 11_000)
        }
    }

    private fun triggerOcr() {
        val bitmap = arCoreController?.lastBitmap ?: frameAnalyzer?.lastBitmap
        if (bitmap == null) {
            speech.speakText("No camera image is available yet.", urgent = true)
            return
        }
        speech.speakText("Reading text.", urgent = true)
        ocrHelper.recognize(
            bitmap,
            onResult = { text ->
                speech.speakText(
                    if (text.isBlank()) "No text found." else text,
                    urgent = true
                )
            },
            onError = {
                speech.speakText("Text reading failed.", urgent = true)
            }
        )
    }

    /**
     * Entry point: try ARCore + Depth API first. Falls back to the CameraX + YOLO pipeline (no
     * depth) whenever ARCore or its Depth API isn't available -- which, per Google's own
     * developer docs, is normal on roughly 1 in 8 active devices, and is also exactly what
     * happens on every Android emulator (ARCore Session creation always fails there with
     * UnavailableDeviceNotCompatibleException; there's no way to test the depth path itself
     * without a real device).
     */
    private fun startCameraPipeline() {
        if (cameraPipelineStarted) return
        tryStartArCore()
    }

    private fun tryStartArCore() {
        try {
            // Per ArCoreApk's documented contract (matching Google's own HelloAR sample): pass
            // true on the first call to allow ARCore's install/update prompt to show, then false
            // on the retry from onResume() after returning from that flow -- at that point
            // INSTALL_REQUESTED/no-op means the user declined, surfaced as
            // UnavailableUserDeclinedInstallationException below. Passing this backwards (as an
            // earlier version of this code did) races the prompt against onResume()'s retry call
            // in the same lifecycle pass and can skip straight past it into the Play Store flow.
            when (ArCoreApk.getInstance().requestInstall(this, !arCoreInstallRequested)) {
                ArCoreApk.InstallStatus.INSTALLED -> {
                    val session = Session(this)
                    val config = session.config
                    if (session.isDepthModeSupported(Config.DepthMode.AUTOMATIC)) {
                        config.depthMode = Config.DepthMode.AUTOMATIC
                        session.configure(config)
                        startArCorePipeline(session)
                    } else {
                        Log.w(TAG, "Device doesn't support ARCore's Depth API; falling back to CameraX (no depth)")
                        session.close()
                        startCameraXFallback()
                    }
                }
                ArCoreApk.InstallStatus.INSTALL_REQUESTED -> {
                    // ARCore's own install/update flow (and possibly Play Store) takes over the
                    // screen; we retry from onResume() when control comes back to us.
                    arCoreInstallRequested = true
                }
            }
        } catch (e: UnavailableUserDeclinedInstallationException) {
            Log.w(TAG, "User declined ARCore install; falling back to CameraX (no depth)", e)
            startCameraXFallback()
        } catch (e: UnavailableDeviceNotCompatibleException) {
            Log.w(TAG, "Device not ARCore-compatible (expected on emulators); falling back to CameraX (no depth)", e)
            startCameraXFallback()
        } catch (e: UnavailableApkTooOldException) {
            Log.w(TAG, "ARCore APK too old; falling back to CameraX (no depth)", e)
            startCameraXFallback()
        } catch (e: UnavailableSdkTooOldException) {
            Log.w(TAG, "ARCore SDK too old; falling back to CameraX (no depth)", e)
            startCameraXFallback()
        } catch (e: Exception) {
            Log.e(TAG, "Unexpected error starting ARCore; falling back to CameraX (no depth)", e)
            startCameraXFallback()
        }
    }

    private fun startArCorePipeline(session: Session) {
        cameraPipelineStarted = true
        usingArCore = true
        arCoreSession = session
        Log.i(TAG, "Using ARCore Depth API pipeline")
        announcePipelineReady()

        val controller = ArCoreCameraController(
            this, session, detector, tracker, spatialLogic, speech, thermalManager, appSettings, haptics,
            ocrHelper, signageReader
        ) { detections, w, h, inferenceMs, depthSummary ->
            Log.d(
                TAG,
                "Detections=${detections.size} inferenceMs=$inferenceMs $depthSummary " +
                    detections.joinToString { "${it.label}:${"%.2f".format(it.confidence)}" }
            )
            runOnUiThread { overlayView.setDetections(detections, w, h) }
        }
        arCoreController = controller

        previewView.visibility = View.GONE
        arGlSurfaceView.visibility = View.VISIBLE
        arGlSurfaceView.setRenderer(controller)
        arGlSurfaceView.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        arGlSurfaceView.onResume()

        try {
            session.resume()
        } catch (e: Exception) {
            Log.e(TAG, "ARCore session.resume() failed; falling back to CameraX (no depth)", e)
            usingArCore = false
            arGlSurfaceView.visibility = View.GONE
            previewView.visibility = View.VISIBLE
            session.close()
            arCoreSession = null
            startCameraXFallback()
        }
    }

    private fun startCameraXFallback() {
        cameraPipelineStarted = true
        usingArCore = false
        Log.i(TAG, "Using CameraX + YOLO pipeline (no depth)")
        announcePipelineReady()
        startCamera()
    }

    private fun announcePipelineReady() {
        updateStatusText()
        speech.speakText(statusText.text.toString(), urgent = false)
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val resolutionSelector = ResolutionSelector.Builder()
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(640, 480),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                    )
                )
                .build()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            val analyzer = FrameAnalyzer(
                detector, tracker, spatialLogic, speech, thermalManager, appSettings, haptics,
                ocrHelper, signageReader
            ) { detections, w, h, inferenceMs ->
                Log.d(
                    TAG,
                    "Detections=${detections.size} inferenceMs=$inferenceMs " +
                        detections.joinToString { "${it.label}:${"%.2f".format(it.confidence)}" }
                )
                runOnUiThread { overlayView.setDetections(detections, w, h) }
            }
            frameAnalyzer = analyzer

            val imageAnalysis = ImageAnalysis.Builder()
                .setResolutionSelector(resolutionSelector)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { it.setAnalyzer(cameraExecutor, analyzer) }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageAnalysis
                )
            } catch (exc: Exception) {
                Log.e(TAG, "Use case binding failed", exc)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    override fun onResume() {
        super.onResume()
        if (!cameraPipelineStarted &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        ) {
            // Retry in case an ARCore install completed via Play Store while we were paused.
            tryStartArCore()
        }
        if (usingArCore) {
            arGlSurfaceView.onResume()
            try {
                arCoreSession?.resume()
            } catch (e: Exception) {
                Log.e(TAG, "ARCore session.resume() failed on onResume", e)
            }
        }
        fallDetector.start()
        batteryMonitor.start()
    }

    override fun onPause() {
        super.onPause()
        fallDetector.stop()
        batteryMonitor.stop()
        if (usingArCore) {
            arCoreSession?.pause()
            arGlSurfaceView.onPause()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        detector.close()
        ocrHelper.close()
        speech.shutdown()
        arCoreController?.shutdown()
        arCoreSession?.close()
    }

    private class FrameAnalyzer(
        private val detector: ObjectDetectorHelper,
        private val tracker: ObjectTracker,
        private val spatialLogic: SpatialLogicEngine,
        private val speech: SpeechManager,
        private val thermalManager: ThermalManager,
        private val settings: AppSettings,
        private val haptics: HapticFeedback,
        private val ocrHelper: OcrHelper,
        private val signageReader: SignageReader,
        private val onResult: (List<ObjectDetectorHelper.Detection>, Int, Int, Long) -> Unit
    ) : ImageAnalysis.Analyzer {
        private var lastInferenceAtMs = 0L
        private var frameCount = 0

        // Same automatic-signage-reading throttle as ArCoreCameraController -- see its
        // maybeRunAutomaticOcr() doc comment for why ocrBusy alone (no timer-cancel logic) is
        // enough here.
        private val ocrBusy = java.util.concurrent.atomic.AtomicBoolean(false)
        private var lastOcrAttemptAtMs = 0L

        /** Exposed for the OCR trigger -- see [ArCoreCameraController.lastBitmap] for why this
         *  is `@Volatile` rather than anything heavier. */
        @Volatile
        var lastBitmap: Bitmap? = null
            private set

        override fun analyze(imageProxy: ImageProxy) {
            try {
                processFrame(imageProxy)
            } catch (e: Exception) {
                // Whole-body safety net: an uncaught exception here doesn't just skip this
                // frame, it terminates the whole app (Thread's default uncaught exception
                // handler kills the process), so tracking/spatial-logic/speech -- not just
                // detection -- all need to be covered, not only the narrower try/catch
                // detection already had around itself.
                Log.e(TAG, "Unexpected error processing a frame; skipping this cycle", e)
            } finally {
                imageProxy.close()
            }
        }

        private fun processFrame(imageProxy: ImageProxy) {
            val nowMs = System.currentTimeMillis()
            if (nowMs - lastInferenceAtMs < thermalManager.recommendedIntervalMs()) {
                // Thermal-adaptive throttle: skip this frame's heavy work, but it still must be
                // closed (by the caller's finally block) so CameraX can deliver the next one.
                return
            }
            lastInferenceAtMs = nowMs
            frameCount++

            var frameWidth = 0
            var frameHeight = 0
            val t0 = System.nanoTime()
            val detections = try {
                val rawBitmap = imageProxy.toBitmap()
                val rotationDegrees = imageProxy.imageInfo.rotationDegrees
                // Rotate up front (rather than inside detect()) so this analyzer's own
                // width/height bookkeeping -- used for the overlay, and for the zone computation
                // -- is in the same upright coordinate space the returned detection boxes come
                // back in.
                val bitmap = if (rotationDegrees != 0) {
                    val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
                    Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true)
                } else {
                    rawBitmap
                }
                frameWidth = bitmap.width
                frameHeight = bitmap.height
                lastBitmap = bitmap
                val result = detector.detect(bitmap, 0)
                maybeRunAutomaticOcr(bitmap)
                result
            } catch (e: Exception) {
                Log.e(TAG, "Detection failed for this frame", e)
                emptyList()
            }
            val inferenceMs = (System.nanoTime() - t0) / 1_000_000
            Log.d(TAG, "Frame #$frameCount ${frameWidth}x$frameHeight inferenceMs=$inferenceMs")

            // No depth source in this fallback pipeline (see MainActivity's ARCore-first
            // decision), so every fused detection carries a null distance; the spatial logic
            // engine treats a confirmed, distance-less object as "in range" once confirmed.
            val fused = detections.map { d ->
                FusedDetection(
                    d.classId, d.label, d.confidence, d.box,
                    distanceMeters = null,
                    zone = DistanceFusion.computeZone(d.box, frameWidth)
                )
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

            onResult(detections, frameWidth, frameHeight, inferenceMs)
        }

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

        companion object {
            private const val OCR_INTERVAL_MS = 2_500L
        }
    }

    companion object {
        private const val TAG = "SightSyncCamera"
    }
}
