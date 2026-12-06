package com.soundpulse.runtime

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

private object Assert {
    fun that(condition: Boolean, message: String) {
        if (!condition) {
            throw IllegalStateException(message)
        }
    }

    fun near(actual: Float, expected: Float, tolerance: Float, label: String) {
        val delta = abs(actual - expected)
        if (delta > tolerance) {
            throw IllegalStateException("$label expected $expected (+/-$tolerance), got $actual")
        }
    }
}

private class FakeEmbeddingExtractor(
    private var nextEmbedding: FloatArray,
) : EmbeddingExtractor {
    override fun extractEmbedding(preprocessedWindow: FloatArray): FloatArray = nextEmbedding

    fun setEmbedding(embedding: FloatArray) {
        nextEmbedding = embedding
    }
}

private class FakeLiteRtInterpreter : LiteRtInterpreter {
    var lastInput: Any? = null

    override fun getInputShape(): IntArray = intArrayOf(1, 96, 101, 1)

    override fun run(input: Any, output: Any) {
        lastInput = input
        val outputArray = output as FloatArray
        for (index in outputArray.indices) {
            outputArray[index] = index.toFloat()
        }
    }
}

fun main() {
    testAudioWindowSegmenter()
    testPrototypeScorerAndMultiFlavors()
    testRuntimePreprocessorAndBoundedGain()
    testTinyCnnFeatureBuilder()
    testTinyCnnEmbeddingExtractor()
    testSpeechPitchEstimator()
    testRuntimePolicyInvariants()
    testLiteRtRuntimeEngineUnifiedPipeline()
    testYamnetNativeWindowSlicingWithoutShortcut()
    testGemma4AudioFeatureBuilder()
    testEmbeddingGemma2AudioExtractorAndRuntimeEngine()
    println("PASS: Runtime verification harness checks succeeded")
}

private fun testAudioWindowSegmenter() {
    val segmenter = AudioWindowSegmenter(windowSamples = 4, hopSamples = 2)
    Assert.that(segmenter.append(floatArrayOf()).isEmpty(), "segmenter should ignore empty append")
    Assert.that(segmenter.append(floatArrayOf(1f, 2f, 3f)).isEmpty(), "segmenter should wait for full window")

    val first = segmenter.append(floatArrayOf(4f, 5f, 6f, 7f))
    Assert.that(first.size == 2, "segmenter should emit two overlapping windows")
    Assert.that(first[0].contentEquals(floatArrayOf(1f, 2f, 3f, 4f)), "first window mismatch")
    Assert.that(first[1].contentEquals(floatArrayOf(3f, 4f, 5f, 6f)), "second window mismatch")

    segmenter.reset()
    Assert.that(segmenter.append(floatArrayOf(9f, 10f, 11f)).isEmpty(), "reset must clear queued samples")
}

private fun testPrototypeScorerAndMultiFlavors() {
    // 1. Single-prototype map constructor
    val scorer =
        PrototypeScorer(
            prototypes =
                mapOf(
                    "speech" to floatArrayOf(1f, 0f),
                    "dog_barking" to floatArrayOf(0f, 1f),
                ),
        )
    val ranked = scorer.score(embedding = floatArrayOf(0.98f, 0.20f), topN = 2)
    Assert.that(ranked.size == 2, "prototype scorer should return requested topN")
    Assert.that(ranked[0].label == "speech", "nearest prototype should rank first")
    Assert.that(ranked[0].distance <= ranked[1].distance, "ranked distances must be ascending")
    Assert.that(ranked[0].confidence >= ranked[1].confidence, "confidence should decrease with distance")

    // 2. Centered M=3 sub-prototype matching (smoke beep OR bell OR siren)
    val mean = floatArrayOf(0.5f, 0.5f, 0.5f)
    val multiScorer =
        PrototypeScorer(
            multiPrototypes =
                mapOf(
                    "fire_alarm" to
                        listOf(
                            floatArrayOf(1f, 0f, 0f),  // Flavor 1: Smoke beep
                            floatArrayOf(0f, 1f, 0f),  // Flavor 2: Hallway bell
                            floatArrayOf(0f, 0f, 1f),  // Flavor 3: Wailing siren
                        ),
                    "doorbell" to listOf(floatArrayOf(-1f, 0f, 0f)),
                    "background" to listOf(floatArrayOf(0f, -1f, 0f)),
                ),
            embeddingMean = mean,
        )
    // Raw embedding [0.5, 0.5, 1.5] -> centered [0, 0, 1] -> matches Flavor 3 (siren)!
    val sirenRes = multiScorer.scoreCalibrated(floatArrayOf(0.5f, 0.5f, 1.5f), temperature = 0.10f, unknownLogitThreshold = 0.30f)
    Assert.that(sirenRes.foregroundCandidates.first().label == "fire_alarm", "Flavor 3 siren should match fire_alarm")
    Assert.that(sirenRes.foregroundCandidates.first().confidence >= 0.85f, "Centered flavor match should have high confidence")
}

private fun testRuntimePreprocessorAndBoundedGain() {
    val config = PreprocessingConfig(4, 1, 1000, 500, 4, 4)
    val preprocessor = RuntimePreprocessor(config)

    val prepared = preprocessor.prepareWindow(floatArrayOf(1f, 2f, 3f, 4f))
    Assert.near(prepared[0], 1f, 1e-4f, "preprocessor first sample")
    Assert.near(prepared[3], 4f, 1e-4f, "preprocessor fourth sample")

    val loudWindow = preprocessor.loudnessDbfs(floatArrayOf(1f, -1f, 1f, -1f))
    Assert.near(loudWindow, 0f, 1e-4f, "loudness for full-scale waveform")

    val silentWindow = preprocessor.loudnessDbfs(floatArrayOf(0f, 0f, 0f, 0f))
    Assert.that(silentWindow < -100f, "silence loudness should be very low")

    // Quiet room signal (-38 dBFS, rms = 0.0125) gets boosted to targetRms = 0.10 (-20 dBFS)
    val quietRoom = floatArrayOf(0.0125f, -0.0125f, 0.0125f, -0.0125f)
    val boosted = preprocessor.normalizeGainBounded(quietRoom)
    Assert.near(preprocessor.loudnessDbfs(boosted), -20f, 0.2f, "bounded RMS gain should level quiet room audio to -20 dBFS")

    // Normal studio signal (-12 dBFS, rms = 0.25) is left untouched
    val studio = floatArrayOf(0.25f, -0.25f, 0.25f, -0.25f)
    val untouched = preprocessor.normalizeGainBounded(studio)
    Assert.near(untouched[0], 0.25f, 1e-5f, "loud studio audio must not be attenuated")
}

private fun testTinyCnnFeatureBuilder() {
    val config = tinyCnnTestConfig()
    val builder = TinyCnnFeatureBuilder(config)
    // Bright sine wave (amplitude 0.9) whose mel bin energy exceeds 1.0 — verifies no flat 0.0 clipping!
    val samples = FloatArray(config.windowSamples)
    for (index in samples.indices) {
        val phase = 2.0 * PI * 440.0 * index.toDouble() / config.sampleRateHz.toDouble()
        samples[index] = (0.9 * sin(phase)).toFloat()
    }

    val tensor = builder.buildImageTensor(samples)
    Assert.that(tensor.size == 1, "TinyCNN tensor batch dimension mismatch")
    Assert.that(tensor[0].size == 96, "TinyCNN tensor height mismatch")
    Assert.that(tensor[0][0].size == 101, "TinyCNN tensor width mismatch")
    Assert.that(tensor[0][0][0].size == 1, "TinyCNN tensor channel mismatch")

    val flat = builder.buildFlatImage(samples)
    var sum = 0.0
    var sumSquares = 0.0
    var maxVal = Float.NEGATIVE_INFINITY
    for (value in flat) {
        Assert.that(!value.isNaN() && !value.isInfinite(), "TinyCNN feature contains non-finite value")
        sum += value
        sumSquares += value * value
        if (value > maxVal) maxVal = value
    }
    val mean = sum / flat.size
    val variance = (sumSquares / flat.size) - (mean * mean)
    Assert.that(variance > 0.5, "TinyCNN dB feature should retain strong variance for a sine wave")
    Assert.that(maxVal > 3.0f, "Peak harmonic mel bin should stand sharply above standardized mean")
    Assert.near(mean.toFloat(), 0f, 0.05f, "TinyCNN standardized sine mean")
    Assert.near(kotlin.math.sqrt(variance).toFloat(), 1f, 0.05f, "TinyCNN standardized sine stddev")

    // Scale invariance of ref=max dB spectrogram: 0.02 amplitude sine produces identical standardized tensor!
    val quietSamples = FloatArray(config.windowSamples) { i -> samples[i] * 0.02f }
    val quietFlat = builder.buildFlatImage(quietSamples)
    Assert.near(quietFlat[1500], flat[1500], 1e-3f, "TinyCNN ref=max dB features must be volume-invariant")

    val silent = builder.buildFlatImage(FloatArray(config.windowSamples))
    for (value in silent) {
        Assert.that(!value.isNaN() && !value.isInfinite(), "Silent TinyCNN feature contains non-finite value")
    }
}

private fun testTinyCnnEmbeddingExtractor() {
    val interpreter = FakeLiteRtInterpreter()
    val extractor =
        TinyCnnEmbeddingExtractor(
            interpreter = interpreter,
            preprocessing = tinyCnnTestConfig(),
            embeddingDim = 4,
        )
    val embedding = extractor.extractEmbedding(FloatArray(tinyCnnTestConfig().windowSamples) { 0.1f })
    val expectedNorm = kotlin.math.sqrt(14.0).toFloat()
    Assert.near(embedding[0], 0f / expectedNorm, 1e-5f, "TinyCNN normalized embedding[0]")
    Assert.near(embedding[3], 3f / expectedNorm, 1e-5f, "TinyCNN normalized embedding[3]")
    var normSq = 0f
    for (v in embedding) {
        normSq += v * v
    }
    Assert.near(normSq, 1f, 1e-5f, "TinyCNN embedding must be unit L2-normalized")
}

private fun testSpeechPitchEstimator() {
    val estimator = SpeechPitchEstimator()
    val sampleRate = 16000
    val freqHz = 120f
    val samples = FloatArray(sampleRate)
    for (index in samples.indices) {
        val phase = (2.0 * PI * freqHz.toDouble() * index.toDouble()) / sampleRate.toDouble()
        samples[index] = sin(phase).toFloat()
    }

    val cue = estimator.estimate(samples, sampleRate)
    Assert.that(cue.bucket == "male_like", "120Hz tone should map to male_like")
    Assert.that(cue.f0Hz in 100f..140f, "pitch estimate should be near expected tone")

    val invalid = estimator.estimate(floatArrayOf(0.1f), 0)
    Assert.that(invalid.bucket == "unknown", "invalid input must produce unknown pitch bucket")
}

private fun testRuntimePolicyInvariants() {
    val policy = RuntimePolicy()
    val candidates = listOf(Candidate("speech", 0.1f, 0.9f))

    val background =
        policy.applyInvariants(
            InferenceResult(
                label = "speech",
                distance = 0.1f,
                confidence = 0.95f,
                confidenceTier = "high",
                topCandidates = candidates,
                flags = InferenceFlags(isUnknown = true, isBackground = true, speechPitchRequired = true),
                speechPitch = SpeechPitchCue(100f, "male_like"),
            ),
        )
    Assert.that(background.label == "background", "background invariant must force label")
    Assert.that(background.confidence <= 0.2f, "background confidence must be capped")
    Assert.that(!background.flags.isUnknown && background.flags.isBackground, "background flags mismatch")
    Assert.that(background.speechPitch == null, "background result cannot carry pitch cue")

    val unknown =
        policy.applyInvariants(
            InferenceResult(
                label = "dog_barking",
                distance = 0.4f,
                confidence = 0.8f,
                confidenceTier = "high",
                topCandidates = candidates,
                flags = InferenceFlags(isUnknown = true, isBackground = false, speechPitchRequired = true),
                speechPitch = SpeechPitchCue(110f, "male_like"),
            ),
        )
    Assert.that(unknown.label == "unknown", "unknown invariant must force label")
    Assert.that(unknown.confidence <= 0.3f, "unknown confidence must be capped")
    Assert.that(unknown.flags.isUnknown && !unknown.flags.isBackground, "unknown flags mismatch")
    Assert.that(unknown.speechPitch == null, "unknown result cannot carry pitch cue")
}

private fun testLiteRtRuntimeEngineUnifiedPipeline() {
    val config = PreprocessingConfig(4, 1, 1000, 500, 3, 3)
    val thresholds =
        ThresholdConfig(
            distanceThreshold = 0.5f,
            loudnessFloorDbfs = -50f,
            unknownRatioThreshold = 0.95f,
            confidenceTiers = ConfidenceTiers(high = 0.8f, medium = 0.5f, low = 0f),
            modes =
                mapOf(
                    "general" to ModeThresholds(0f, 0f, emptySet()),
                    "focus" to ModeThresholds(-0.03f, 2f, emptySet()),
                    "sleep" to ModeThresholds(-0.08f, 4f, setOf("speech")),
                ),
            softmaxTemperature = 0.10f,
            unknownLogitThreshold = 0.30f,
            minForegroundProbability = 0.35f,
        )
    val extractor = FakeEmbeddingExtractor(floatArrayOf(1f, 0f, 0f))
    val engine =
        LiteRtRuntimeEngine(
            preprocessing = config,
            thresholds = thresholds,
            embeddingExtractor = extractor,
            prototypeScorer =
                PrototypeScorer(
                    mapOf(
                        "speech" to floatArrayOf(1f, 0f, 0f),
                        "dog_barking" to floatArrayOf(0f, 1f, 0f),
                        "background" to floatArrayOf(-1f, 0f, 0f),
                    ),
                ),
        )

    val idle = engine.pushAudioPcm(floatArrayOf(0.5f, -0.5f, 0.5f, -0.5f))
    Assert.that(idle.isEmpty(), "engine should not emit results before start")

    engine.start(Mode.GENERAL)
    val active = engine.pushAudioPcm(floatArrayOf(0.5f, -0.5f, 0.5f, -0.5f))
    Assert.that(active.size == 1, "engine should emit one window result")
    Assert.that(active[0].label == "speech", "best embedding match should classify as speech")
    Assert.that(active[0].confidence >= 0.85f, "strong match should yield high shared probability, got ${active[0].confidence}")
    Assert.that(active[0].flags.speechPitchRequired && active[0].speechPitch != null, "speech output should include pitch cue")

    // Orthogonal out-of-scope sound [0, 0, 1] falls below unknownLogitThreshold (0.30) -> unknown!
    extractor.setEmbedding(floatArrayOf(0f, 0f, 1f))
    val unknown = engine.inferWindow(floatArrayOf(0.5f, -0.5f, 0.5f, -0.5f))
    Assert.that(unknown.label == "unknown" && unknown.flags.isUnknown, "orthogonal unlisted sound should route to unknown, got ${unknown.label}")

    // Custom user-recorded sound overrides cleanly
    engine.updatePrototype("custom_kettle", floatArrayOf(0f, 0f, 1f))
    val custom = engine.inferWindow(floatArrayOf(0.5f, -0.5f, 0.5f, -0.5f))
    Assert.that(custom.label == "custom_kettle" && custom.confidence >= 0.85f, "custom user sound should match with high confidence")
    engine.resetPrototype("custom_kettle")

    // Silence below -50 dBFS stays background (never boosted by bounded gain!)
    extractor.setEmbedding(floatArrayOf(1f, 0f, 0f))
    val quietBg = engine.inferWindow(floatArrayOf(0.001f, -0.001f, 0.001f, -0.001f))
    Assert.that(quietBg.label == "background" && quietBg.flags.isBackground, "quiet room hum below -50 dBFS must stay background")

    // Sleep mode suppresses speech
    engine.updateMode(Mode.SLEEP)
    val sleepResult = engine.inferWindow(floatArrayOf(0.5f, -0.5f, 0.5f, -0.5f))
    Assert.that(sleepResult.label == "background", "sleep mode suppression should route speech to background")

    engine.stop()
    Assert.that(engine.pushAudioPcm(floatArrayOf(0.5f, -0.5f, 0.5f, -0.5f)).isEmpty(), "engine should stop emitting after stop()")
}

private fun testYamnetNativeWindowSlicingWithoutShortcut() {
    var receivedSize = -1
    var receivedFirstValue = -1f
    val fakeYamnetInterpreter =
        object : LiteRtInterpreter {
            override fun getInputShape(): IntArray = intArrayOf(1)

            override fun run(input: Any, output: Any) {
                val wav = input as FloatArray
                receivedSize = wav.size
                receivedFirstValue = wav[0]
                val emb = output as FloatArray
                emb[0] = 3f
                emb[1] = 4f
            }
        }

    val yamnetExtractor = LiteRtEmbeddingExtractor(fakeYamnetInterpreter, embeddingDim = 2)
    val fullSecond = FloatArray(16_000) { it.toFloat() }
    val emb = yamnetExtractor.extractEmbedding(fullSecond)
    Assert.that(receivedSize == YAMNET_NATIVE_WINDOW_SAMPLES, "YAMNet extractor must slice 16,000 -> 15,360 samples")
    Assert.near(receivedFirstValue, 320f, 1e-4f, "YAMNet slice should be centered (start offset 320)")
    Assert.near(emb[0], 0.6f, 1e-5f, "YAMNet embedding must be L2-normalized")
    Assert.near(emb[1], 0.8f, 1e-5f, "YAMNet embedding must be L2-normalized")
}

private fun tinyCnnTestConfig(): PreprocessingConfig =
    PreprocessingConfig(
        sampleRateHz = 16000,
        channels = 1,
        windowDurationMs = 1000,
        hopDurationMs = 480,
        tinyCnnEmbeddingDim = 1024,
        yamnetEmbeddingDim = 1024,
        stft = StftConfig(nFft = 512, hopLength = 160, winLength = 480, window = "hann", center = false),
        mel = MelConfig(nMels = 96, fMinHz = 0f, fMaxHz = 8000f, power = 2f, logOffset = 0.001f),
        normalization = NormalizationConfig(type = "log_mel", clipMinDb = -80f, clipMaxDb = 0f),
    )

private fun testGemma4AudioFeatureBuilder() {
    val builder = Gemma4AudioFeatureBuilder()
    val sampleRate = 16_000
    val sine1s = FloatArray(sampleRate) { i ->
        kotlin.math.sin(2.0 * kotlin.math.PI * 440.0 * i.toDouble() / sampleRate.toDouble()).toFloat()
    }
    val features = builder.buildFeatures(sine1s)
    Assert.that(features.numFrames == 99, "1s clip must produce 99 Gemma4 mel frames, got ${features.numFrames}")
    Assert.that(features.featureSize == 128, "Gemma4 mel bins must be 128, got ${features.featureSize}")
    Assert.that(features.mask.size == 99 && features.mask.all { it }, "All 99 frames of 1s aligned clip must be unmasked")
}

private fun testEmbeddingGemma2AudioExtractorAndRuntimeEngine() {
    var encoderCalls = 0
    var adapterCalls = 0
    var closedEncoder = false
    var closedAdapter = false

    val fakeEncoder = object : SignatureLiteRtInterpreter {
        override fun runSignature(signatureName: String, inputs: Map<String, Any>, outputs: Map<String, Any>) {
            Assert.that(signatureName == "serving_default", "Unexpected encoder signature: $signatureName")
            encoderCalls += 1
            val inPrevFeatures = inputs["prev_features"] as Array<Array<FloatArray>>
            val chunkInClip = ((encoderCalls - 1) % 3) + 1
            if (chunkInClip == 1) {
                Assert.near(inPrevFeatures[0][0][0], 0f, 1e-6f, "Preallocated state must be zeroed between clips")
            }
            val outFeatures = outputs["features"] as Array<Array<FloatArray>>
            val outMask = outputs["mask"] as Array<BooleanArray>
            val stateFeatures = outputs["prev_features"] as Array<Array<FloatArray>>
            stateFeatures[0][0][0] = encoderCalls.toFloat()

            val validCount = when (chunkInClip) {
                1 -> 4
                2 -> 2
                else -> 0
            }
            for (t in 0 until 12) {
                outMask[0][t] = t < validCount
                for (d in 0 until 1536) {
                    outFeatures[0][t][d] = if (t < validCount) chunkInClip.toFloat() else 0f
                }
            }
        }

        override fun close() {
            closedEncoder = true
        }
    }

    val fakeAdapter = object : SignatureLiteRtInterpreter {
        override fun runSignature(signatureName: String, inputs: Map<String, Any>, outputs: Map<String, Any>) {
            Assert.that(signatureName == "audio_adapter_12", "Unexpected adapter signature: $signatureName")
            adapterCalls += 1
            val inFeatures = inputs["features"] as Array<Array<FloatArray>>
            val inMask = inputs["mask"] as Array<BooleanArray>
            val out = outputs["output_0"] as Array<Array<FloatArray>>
            for (t in 0 until 12) {
                out[0][t].fill(0f)
                if (inMask[0][t]) {
                    out[0][t][0] = inFeatures[0][t][0]
                    out[0][t][1] = 1f
                }
            }
        }

        override fun close() {
            closedAdapter = true
        }
    }

    val extractor = EmbeddingGemma2AudioExtractor(fakeEncoder, fakeAdapter, embeddingDim = 512)
    val pcm1s = FloatArray(16_000) { i ->
        kotlin.math.sin(2.0 * kotlin.math.PI * 440.0 * i.toDouble() / 16_000.0).toFloat()
    }
    val emb1 = extractor.extractEmbedding(pcm1s)
    val emb2 = extractor.extractEmbedding(pcm1s)
    Assert.that(encoderCalls == 6 && adapterCalls == 4, "Expected clean buffer reuse across 2 clips")
    Assert.near(emb1[0], 0.8f, 1e-4f, "Clip 1 pooled normalized[0]")
    Assert.near(emb2[0], 0.8f, 1e-4f, "Clip 2 pooled normalized[0] after buffer reset")

    val protoDoor = FloatArray(512).apply {
        this[0] = 0.8f
        this[1] = 0.6f
    }
    val protoBark = FloatArray(512).apply {
        this[2] = 1.0f
    }
    val thresholds = ThresholdConfig(
        distanceThreshold = 0.85f,
        loudnessFloorDbfs = -50f,
        unknownRatioThreshold = 0.92f,
        confidenceTiers = ConfidenceTiers(high = 0.8f, medium = 0.6f, low = 0.4f),
        modes = mapOf("general" to ModeThresholds(0f, 0f, emptySet())),
    )
    val engine = LiteRtRuntimeEngine(
        preprocessing = PreprocessingConfig(16_000, 1, 1000, 500, 1024, 1024, 512),
        thresholds = thresholds,
        embeddingExtractor = extractor,
        prototypeScorer = PrototypeScorer(mapOf("door_knock" to protoDoor, "dog_barking" to protoBark)),
    )
    val result = engine.inferWindow(pcm1s)
    Assert.that(result.label == "door_knock" && result.confidence >= 0.85f, "EmbeddingGemma2 engine should detect door_knock with high confidence")

    extractor.close()
    Assert.that(closedEncoder && closedAdapter, "Extractor.close() must close both encoder and adapter interpreters")
}
