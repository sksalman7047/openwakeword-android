

package com.openwakeword

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.core.content.ContextCompat
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

class OpenWakeWord private constructor(
    private val context: Context,
    private val wakeWordModelSource: ModelSource,
    private val threshold: Float,
    private val debounceMs: Long,
) {

    enum class BuiltInModel(
        internal val assetPath: String,
        val displayName: String
    ) {
        HEY_JARVIS("openwakeword/hey_jarvis_v0.1.onnx", "Hey Jarvis"),
        ALEXA("openwakeword/alexa_v0.1.onnx", "Alexa"),
        HEY_MYCROFT("openwakeword/hey_mycroft_v0.1.onnx", "Hey Mycroft")
    }

    fun interface OnDetectionListener {
        fun onDetected(score: Float)
    }

    fun interface OnScoreListener {
        fun onScore(score: Float)
    }

    class Builder(private val context: Context) {

        private var modelSource: ModelSource =
            ModelSource.BuiltIn(BuiltInModel.HEY_JARVIS)

        private var threshold = 0.5f
        private var debounceMs = 2000L

        fun setModel(model: BuiltInModel) = apply {
            modelSource = ModelSource.BuiltIn(model)
        }

        fun setModelAsset(assetPath: String) = apply {
            modelSource = ModelSource.Asset(assetPath)
        }

        fun setModelBytes(bytes: ByteArray) = apply {
            modelSource = ModelSource.Raw(bytes)
        }

        fun setThreshold(threshold: Float) = apply {
            this.threshold = threshold.coerceIn(0.01f, 0.99f)
        }

        fun setDebounceMs(ms: Long) = apply {
            debounceMs = ms.coerceAtLeast(0)
        }

        fun build(): OpenWakeWord = OpenWakeWord(
            context.applicationContext,
            modelSource,
            threshold,
            debounceMs
        )
    }

    internal sealed class ModelSource {
        data class BuiltIn(val model: BuiltInModel) : ModelSource()
        data class Asset(val path: String) : ModelSource()
        data class Raw(val bytes: ByteArray) : ModelSource()
    }

    companion object {
        private const val TAG = "OpenWakeWord"
        private const val SAMPLE_RATE = 16000
        private const val FRAME_SAMPLES = 1280
        private const val MEL_CONTEXT_SAMPLES = 480
        private const val MEL_BINS = 32
        private const val MEL_WINDOW_FRAMES = 76
        private const val EMBEDDING_DIM = 96
        private const val FEATURE_WINDOW = 16
        private const val FEATURE_BUFFER_MAX = 120
        private const val MEL_BUFFER_MAX = 970
        private const val SKIP_INITIAL_PREDICTIONS = 5
        private const val RAW_BUFFER_SECONDS = 10
        private const val SCORE_INTERVAL_MS = 1000L
    }

    private var ortEnv: OrtEnvironment? = null
    private var melSpecSession: OrtSession? = null
    private var embeddingSession: OrtSession? = null
    private var wakeWordSession: OrtSession? = null
    private var wakeWordInputName: String? = null

    private var audioRecord: AudioRecord? = null
    private var processingThread: Thread? = null

    @Volatile
    private var isRunning = false

    private var listener: OnDetectionListener? = null
    private var scoreListener: OnScoreListener? = null

    private var lastDetectionTime = 0L
    private var lastScoreCallbackTime = 0L
    private var predictionCount = 0

    private lateinit var rawBuffer: FloatArray
    private var rawWritePos = 0
    private var rawTotalWritten = 0L

    private val melBuffer = ArrayList<FloatArray>()
    private val featureBuffer = ArrayList<FloatArray>()

    private val mainHandler = Handler(Looper.getMainLooper())

    // ---------------------------------------------------------
    // Start
    // ---------------------------------------------------------

    fun start(listener: OnDetectionListener) {
        startInternal(listener, null)
    }

    fun start(
        listener: OnDetectionListener,
        scoreListener: OnScoreListener
    ) {
        startInternal(listener, scoreListener)
    }

    private fun startInternal(
        listener: OnDetectionListener,
        scoreListener: OnScoreListener?
    ) {
        if (isRunning) return

        this.listener = listener
        this.scoreListener = scoreListener
        isRunning = true

        processingThread = Thread({

            android.os.Process.setThreadPriority(
                android.os.Process.THREAD_PRIORITY_AUDIO
            )

            try {
                Log.d(TAG, "Initializing ONNX models")

                if (melSpecSession == null) {
                    initModels()
                }

                initBuffers()

                Log.d(TAG, "Models initialized")

                if (!initAudioRecord()) {
                    Log.e(TAG, "AudioRecord initialization failed")
                    return@Thread
                }

                Log.d(TAG, "AudioRecord initialized")

                audioLoop()

            } catch (e: Exception) {
                Log.e(TAG, "Processing thread error", e)

            } finally {
                releaseAudioRecord()
                Log.d(TAG, "AudioRecord released")
            }

        }, "OpenWakeWord")

        processingThread?.start()
    }

    fun stop() {
        isRunning = false

        processingThread?.join(3000)

        processingThread = null
        releaseAudioRecord()
    }

    fun release() {
        stop()

        try {
            wakeWordSession?.close()
            embeddingSession?.close()
            melSpecSession?.close()
            ortEnv?.close()

        } catch (e: Exception) {
            Log.w(TAG, "Error releasing ONNX sessions", e)
        }

        wakeWordSession = null
        embeddingSession = null
        melSpecSession = null
        ortEnv = null

        listener = null
        scoreListener = null
    }

    // ---------------------------------------------------------
    // Model loading
    // ---------------------------------------------------------

    private fun initModels() {

        ortEnv = OrtEnvironment.getEnvironment()

        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(1)
            setInterOpNumThreads(1)
        }

        melSpecSession = ortEnv!!.createSession(
            loadAsset("openwakeword/melspectrogram.onnx"),
            opts
        )

        embeddingSession = ortEnv!!.createSession(
            loadAsset("openwakeword/embedding_model.onnx"),
            opts
        )

        val modelBytes = when (val src = wakeWordModelSource) {
            is ModelSource.BuiltIn -> loadAsset(src.model.assetPath)
            is ModelSource.Asset -> loadAsset(src.path)
            is ModelSource.Raw -> src.bytes
        }

        wakeWordSession = ortEnv!!.createSession(
            modelBytes,
            opts
        )

        wakeWordInputName = wakeWordSession!!.inputNames.first()

        Log.d(TAG, "Models loaded: $wakeWordInputName")
    }

    private fun loadAsset(name: String): ByteArray {
        return context.assets.open(name).use {
            it.readBytes()
        }
    }

    // ---------------------------------------------------------
    // Buffers
    // ---------------------------------------------------------

    private fun initBuffers() {

        rawBuffer = FloatArray(
            SAMPLE_RATE * RAW_BUFFER_SECONDS
        )

        rawWritePos = 0
        rawTotalWritten = 0L

        melBuffer.clear()

        repeat(MEL_WINDOW_FRAMES) {
            melBuffer.add(
                FloatArray(MEL_BINS) { 1.0f }
            )
        }

        featureBuffer.clear()

        repeat(FEATURE_WINDOW) {
            featureBuffer.add(
                FloatArray(EMBEDDING_DIM)
            )
        }

        predictionCount = 0
        lastDetectionTime = 0L
        lastScoreCallbackTime = 0L
    }

    // ---------------------------------------------------------
    // Audio capture
    // ---------------------------------------------------------

    private fun initAudioRecord(): Boolean {

        if (
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.RECORD_AUDIO
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            Log.e(TAG, "RECORD_AUDIO permission missing")
            return false
        }

        val bufferSize = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )

        if (
            bufferSize == AudioRecord.ERROR ||
            bufferSize == AudioRecord.ERROR_BAD_VALUE
        ) {
            Log.e(TAG, "Invalid AudioRecord buffer size: $bufferSize")
            return false
        }

        return try {

            audioRecord = AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufferSize.coerceAtLeast(FRAME_SAMPLES * 4)
            )

            val initialized =
                audioRecord?.state == AudioRecord.STATE_INITIALIZED

            Log.d(TAG, "AudioRecord initialized: $initialized")

            initialized

        } catch (e: Exception) {

            Log.e(TAG, "Failed to create AudioRecord", e)
            false
        }
    }

    private fun releaseAudioRecord() {

        try {
            audioRecord?.stop()
        } catch (_: Exception) {
        }

        try {
            audioRecord?.release()
        } catch (_: Exception) {
        }

        audioRecord = null
    }

    // ---------------------------------------------------------
    // Main processing loop
    // ---------------------------------------------------------

    private fun audioLoop() {

        val recorder = audioRecord ?: return

        try {
            recorder.startRecording()
        } catch (e: Exception) {
            Log.e(TAG, "startRecording failed", e)
            return
        }

        if (recorder.recordingState != AudioRecord.RECORDSTATE_RECORDING) {
            Log.e(TAG, "AudioRecord is not recording")
            return
        }

        Log.d(TAG, "AUDIO LOOP STARTED")

        val frame = ShortArray(FRAME_SAMPLES)

        while (isRunning) {

            val read = recorder.read(
                frame,
                0,
                FRAME_SAMPLES
            )

            if (read < 0) {
                Log.e(TAG, "AudioRecord read error: $read")
                break
            }

            if (read != FRAME_SAMPLES) continue

            addToRawBuffer(frame)

            if (
                rawTotalWritten <
                FRAME_SAMPLES + MEL_CONTEXT_SAMPLES
            ) continue

            val audioSlice = getLastNSamples(
                FRAME_SAMPLES + MEL_CONTEXT_SAMPLES
            )

            val newMelFrames =
                computeMelSpectrogram(audioSlice) ?: continue

            for (melFrame in newMelFrames) {
                melBuffer.add(melFrame)
            }

            while (melBuffer.size > MEL_BUFFER_MAX) {
                melBuffer.removeAt(0)
            }

            if (melBuffer.size >= MEL_WINDOW_FRAMES) {

                val start = melBuffer.size - MEL_WINDOW_FRAMES

                val melWindow = ArrayList<FloatArray>(
                    MEL_WINDOW_FRAMES
                )

                for (i in start until melBuffer.size) {
                    melWindow.add(melBuffer[i])
                }

                val embedding =
                    computeEmbedding(melWindow) ?: continue

                featureBuffer.add(embedding)

                while (featureBuffer.size > FEATURE_BUFFER_MAX) {
                    featureBuffer.removeAt(0)
                }
            }

            if (featureBuffer.size >= FEATURE_WINDOW) {

                predictionCount++

                if (
                    predictionCount <= SKIP_INITIAL_PREDICTIONS
                ) continue

                val fStart =
                    featureBuffer.size - FEATURE_WINDOW

                val features = ArrayList<FloatArray>(
                    FEATURE_WINDOW
                )

                for (i in fStart until featureBuffer.size) {
                    features.add(featureBuffer[i])
                }

                val score = runWakeWordModel(features)

                // Send live score approximately once per second.
                val now = System.currentTimeMillis()

                if (
                    now - lastScoreCallbackTime >=
                    SCORE_INTERVAL_MS
                ) {
                    lastScoreCallbackTime = now

                    Log.d(TAG, "LIVE WAKE SCORE: $score")

                    val scoreCb = scoreListener

                    mainHandler.post {
                        scoreCb?.onScore(score)
                    }
                }

                // Original wake word detection logic.
                if (score >= threshold) {

                    val detectionTime =
                        System.currentTimeMillis()

                    if (
                        detectionTime - lastDetectionTime >
                        debounceMs
                    ) {

                        lastDetectionTime = detectionTime

                        Log.d(
                            TAG,
                            "Wake word detected! score=$score"
                        )

                        val cb = listener

                        mainHandler.post {
                            cb?.onDetected(score)
                        }
                    }
                }
            }
        }

        Log.d(TAG, "AUDIO LOOP STOPPED")
    }

    // ---------------------------------------------------------
    // Ring buffer helpers
    // ---------------------------------------------------------

    private fun addToRawBuffer(frame: ShortArray) {

        for (sample in frame) {

            rawBuffer[rawWritePos] = sample.toFloat()

            rawWritePos =
                (rawWritePos + 1) % rawBuffer.size
        }

        rawTotalWritten += frame.size
    }

    private fun getLastNSamples(n: Int): FloatArray {

        val result = FloatArray(n)

        val available = minOf(
            n,
            rawBuffer.size,
            rawTotalWritten.toInt()
        )

        var readPos =
            (rawWritePos - available + rawBuffer.size) %
                rawBuffer.size

        for (i in 0 until available) {

            result[n - available + i] = rawBuffer[readPos]

            readPos =
                (readPos + 1) % rawBuffer.size
        }

        return result
    }

    // ---------------------------------------------------------
    // ONNX inference: Mel spectrogram
    // ---------------------------------------------------------

    private fun computeMelSpectrogram(
        audio: FloatArray
    ): List<FloatArray>? {

        val env = ortEnv ?: return null
        val session = melSpecSession ?: return null

        return try {

            OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(audio),
                longArrayOf(1, audio.size.toLong())
            ).use { input ->

                session.run(
                    mapOf("input" to input)
                ).use { result ->

                    val output = result[0] as OnnxTensor

                    val shape = output.info.shape
                    val flat = output.floatBuffer

                    val numFrames = shape[2].toInt()
                    val numBins = shape[3].toInt()

                    ArrayList<FloatArray>(numFrames).also { frames ->

                        for (f in 0 until numFrames) {

                            val melFrame = FloatArray(numBins)

                            for (b in 0 until numBins) {

                                melFrame[b] =
                                    flat.get(f * numBins + b) /
                                    10.0f + 2.0f
                            }

                            frames.add(melFrame)
                        }
                    }
                }
            }

        } catch (e: Exception) {

            Log.e(TAG, "Mel spectrogram error", e)
            null
        }
    }

    // ---------------------------------------------------------
    // ONNX inference: Embedding
    // ---------------------------------------------------------

    private fun computeEmbedding(
        melWindow: List<FloatArray>
    ): FloatArray? {

        val env = ortEnv ?: return null
        val session = embeddingSession ?: return null

        return try {

            val flatData = FloatArray(
                MEL_WINDOW_FRAMES * MEL_BINS
            )

            for (i in 0 until MEL_WINDOW_FRAMES) {

                System.arraycopy(
                    melWindow[i],
                    0,
                    flatData,
                    i * MEL_BINS,
                    MEL_BINS
                )
            }

            OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(flatData),
                longArrayOf(
                    1,
                    MEL_WINDOW_FRAMES.toLong(),
                    MEL_BINS.toLong(),
                    1
                )
            ).use { input ->

                session.run(
                    mapOf("input_1" to input)
                ).use { result ->

                    val buf =
                        (result[0] as OnnxTensor).floatBuffer

                    FloatArray(EMBEDDING_DIM) {
                        buf.get(it)
                    }
                }
            }

        } catch (e: Exception) {

            Log.e(TAG, "Embedding error", e)
            null
        }
    }

    // ---------------------------------------------------------
    // ONNX inference: Wake word
    // ---------------------------------------------------------

    private fun runWakeWordModel(
        features: List<FloatArray>
    ): Float {

        val env = ortEnv ?: return 0f
        val session = wakeWordSession ?: return 0f
        val inputName = wakeWordInputName ?: return 0f

        return try {

            val flatData = FloatArray(
                FEATURE_WINDOW * EMBEDDING_DIM
            )

            for (i in 0 until FEATURE_WINDOW) {

                System.arraycopy(
                    features[i],
                    0,
                    flatData,
                    i * EMBEDDING_DIM,
                    EMBEDDING_DIM
                )
            }

            OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(flatData),
                longArrayOf(
                    1,
                    FEATURE_WINDOW.toLong(),
                    EMBEDDING_DIM.toLong()
                )
            ).use { input ->

                session.run(
                    mapOf(inputName to input)
                ).use { result ->

                    (result[0] as OnnxTensor)
                        .floatBuffer.get(0)
                }
            }

        } catch (e: Exception) {

            Log.e(TAG, "Wake word model error", e)
            0f
        }
    }
}
