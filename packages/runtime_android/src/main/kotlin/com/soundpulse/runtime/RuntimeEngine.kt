package com.soundpulse.runtime

/**
 * Runtime seam for continuous audio inference.
 */
interface RuntimeEngine {
    fun start(mode: Mode)
    fun stop()
    fun updateMode(mode: Mode)
    fun pushAudioPcm(samplesPcmFloat32: FloatArray): List<InferenceResult>
    fun inferWindow(windowPcmFloat32: FloatArray): InferenceResult
    fun extractEmbedding(windowPcmFloat32: FloatArray): FloatArray
    fun updatePrototype(label: String, embedding: FloatArray)
    fun resetPrototype(label: String)
}

class LiteRtRuntimeEngine(
    private val preprocessing: PreprocessingConfig,
    private val thresholds: ThresholdConfig,
    private val embeddingExtractor: EmbeddingExtractor,
    private val prototypeScorer: PrototypeScorer,
    private val policy: RuntimePolicy = RuntimePolicy(),
    private val pitchEstimator: SpeechPitchEstimator = SpeechPitchEstimator(),
    private val topN: Int = 3,
) : RuntimeEngine {
    private val segmenter = AudioWindowSegmenter(preprocessing.windowSamples, preprocessing.hopSamples)
    private val preprocessor = RuntimePreprocessor(preprocessing)
    private var currentMode: Mode = Mode.GENERAL
    private var monitoring = false

    override fun start(mode: Mode) {
        currentMode = mode
        monitoring = true
        segmenter.reset()
    }

    override fun stop() {
        monitoring = false
        segmenter.reset()
    }

    override fun updateMode(mode: Mode) {
        currentMode = mode
    }

    override fun pushAudioPcm(samplesPcmFloat32: FloatArray): List<InferenceResult> {
        if (!monitoring) {
            return emptyList()
        }
        return segmenter
            .append(samplesPcmFloat32)
            .map { inferWindow(it) }
    }

    override fun inferWindow(windowPcmFloat32: FloatArray): InferenceResult {
        val rawWindow = preprocessor.prepareWindow(windowPcmFloat32)
        val loudnessDbfs = preprocessor.loudnessDbfs(rawWindow)
        val modeThresholds = thresholds.modes[currentMode.key]

        val effectiveLoudnessFloor = thresholds.loudnessFloorDbfs + (modeThresholds?.loudnessFloorDeltaDb ?: 0f)
        val suppressedClasses = modeThresholds?.suppressedClasses ?: emptySet()
        val lowEnergy = loudnessDbfs < effectiveLoudnessFloor

        // Level quiet room microphone audio only AFTER passing the raw silence gate
        val leveledWindow = if (lowEnergy) rawWindow else preprocessor.normalizeGainBounded(rawWindow)
        val rawEmbedding = embeddingExtractor.extractEmbedding(leveledWindow)

        // Stricter modes (negative distanceThresholdDelta) gently raise the unknown bar & min probability
        val strictnessOffset = (-(modeThresholds?.distanceThresholdDelta ?: 0f)).coerceAtLeast(0f)
        val effectiveUnknownLogit = thresholds.unknownLogitThreshold + strictnessOffset * 0.5f
        val effectiveMinFgProb = (thresholds.minForegroundProbability + strictnessOffset * 0.5f).coerceAtMost(0.65f)

        val scored =
            prototypeScorer.scoreCalibrated(
                rawEmbedding = rawEmbedding,
                temperature = thresholds.softmaxTemperature,
                unknownLogitThreshold = effectiveUnknownLogit,
                topN = topN,
            )

        val ranked = scored.foregroundCandidates
        val best = ranked.firstOrNull()
        val bestConf = best?.confidence ?: 0f
        val suppressedByMode = best != null && best.label in suppressedClasses
        val backgroundWins = scored.backgroundProb >= bestConf && scored.backgroundProb >= scored.unknownProb

        val isBackground = best == null || lowEnergy || suppressedByMode || backgroundWins
        val isUnknown = !isBackground && (scored.unknownProb >= bestConf || bestConf < effectiveMinFgProb)

        val outputLabel =
            when {
                isBackground -> "background"
                isUnknown -> "unknown"
                else -> best!!.label
            }
        val confidence =
            when {
                isBackground -> scored.backgroundProb.coerceIn(0f, 1f)
                else -> bestConf.coerceIn(0f, 1f)
            }
        val tier = confidenceTier(confidence, thresholds.confidenceTiers)
        val speechPitchRequired = outputLabel == "speech" && !isUnknown && !isBackground
        val speechPitch =
            if (speechPitchRequired) {
                pitchEstimator.estimate(rawWindow, preprocessing.sampleRateHz)
            } else {
                null
            }

        val raw =
            InferenceResult(
                label = outputLabel,
                distance = best?.distance ?: 2f,
                confidence = confidence,
                confidenceTier = tier,
                topCandidates = ranked,
                flags =
                    InferenceFlags(
                        isUnknown = isUnknown,
                        isBackground = isBackground,
                        speechPitchRequired = speechPitchRequired,
                    ),
                speechPitch = speechPitch,
            )

        return policy.applyInvariants(raw)
    }

    override fun extractEmbedding(windowPcmFloat32: FloatArray): FloatArray {
        val floorDbfs = thresholds.loudnessFloorDbfs
        if (windowPcmFloat32.size <= preprocessing.windowSamples) {
            val raw = preprocessor.prepareWindow(windowPcmFloat32)
            val leveled = if (preprocessor.loudnessDbfs(raw) < floorDbfs) raw else preprocessor.normalizeGainBounded(raw)
            return l2NormalizeInPlace(embeddingExtractor.extractEmbedding(leveled).copyOf())
        }

        val tempSegmenter = AudioWindowSegmenter(preprocessing.windowSamples, preprocessing.hopSamples)
        val patches = tempSegmenter.append(windowPcmFloat32)
        if (patches.isEmpty()) {
            val raw = preprocessor.prepareWindow(windowPcmFloat32)
            val leveled = if (preprocessor.loudnessDbfs(raw) < floorDbfs) raw else preprocessor.normalizeGainBounded(raw)
            return l2NormalizeInPlace(embeddingExtractor.extractEmbedding(leveled).copyOf())
        }

        var accumulated: FloatArray? = null
        var count = 0
        for (patch in patches) {
            val raw = preprocessor.prepareWindow(patch)
            if (preprocessor.loudnessDbfs(raw) < floorDbfs) continue
            val leveled = preprocessor.normalizeGainBounded(raw)
            val emb = l2NormalizeInPlace(embeddingExtractor.extractEmbedding(leveled).copyOf())
            if (accumulated == null) {
                accumulated = FloatArray(emb.size)
            }
            for (i in emb.indices) {
                accumulated[i] += emb[i]
            }
            count++
        }

        if (accumulated != null && count > 0) {
            for (i in accumulated.indices) {
                accumulated[i] /= count
            }
            return l2NormalizeInPlace(accumulated)
        }

        val raw = preprocessor.prepareWindow(windowPcmFloat32)
        return l2NormalizeInPlace(embeddingExtractor.extractEmbedding(raw).copyOf())
    }

    override fun updatePrototype(label: String, embedding: FloatArray) {
        prototypeScorer.updatePrototype(label, l2NormalizeInPlace(embedding.copyOf()))
    }

    override fun resetPrototype(label: String) {
        prototypeScorer.resetPrototype(label)
    }

    private fun confidenceTier(confidence: Float, tiers: ConfidenceTiers): String {
        return when {
            confidence >= tiers.high -> "high"
            confidence >= tiers.medium -> "medium"
            else -> "low"
        }
    }
}

private val Mode.key: String
    get() =
        when (this) {
            Mode.GENERAL -> "general"
            Mode.FOCUS -> "focus"
            Mode.SLEEP -> "sleep"
        }
