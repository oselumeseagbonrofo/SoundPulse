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
        val preprocessedWindow = preprocessor.prepareWindow(windowPcmFloat32)
        val loudnessDbfs = preprocessor.loudnessDbfs(preprocessedWindow)
        val inference = embeddingExtractor.extractWithScores(preprocessedWindow)
        val modeThresholds = thresholds.modes[currentMode.key]

        val effectiveDistanceThreshold =
            thresholds.distanceThreshold + (modeThresholds?.distanceThresholdDelta ?: 0f)
        val effectiveLoudnessFloor = thresholds.loudnessFloorDbfs + (modeThresholds?.loudnessFloorDeltaDb ?: 0f)
        val suppressedClasses = modeThresholds?.suppressedClasses ?: emptySet()
        val lowEnergy = loudnessDbfs < effectiveLoudnessFloor

        val audioSetScores = inference.audioSetScores
        if (audioSetScores != null && audioSetScores.size >= YAMNET_AUDIOSET_NUM_CLASSES) {
            return inferFromAudioSetAndPersonalization(
                preprocessedWindow = preprocessedWindow,
                embedding = inference.embedding,
                audioSetScores = audioSetScores,
                lowEnergy = lowEnergy,
                effectiveDistanceThreshold = effectiveDistanceThreshold,
                modeDistanceDelta = modeThresholds?.distanceThresholdDelta ?: 0f,
                suppressedClasses = suppressedClasses,
            )
        }

        val ranked = prototypeScorer.score(inference.embedding, topN)
        val best = ranked.firstOrNull()
        val second = ranked.getOrNull(1)

        val noBest = best == null
        val suppressedByMode = best?.label in suppressedClasses
        val distanceUnknown = (best?.distance ?: Float.MAX_VALUE) > effectiveDistanceThreshold
        val ambiguityRatio = when {
            best == null || second == null || second.distance <= 1e-6f -> 0f
            else -> best.distance / second.distance
        }
        val ambiguousUnknown = ambiguityRatio >= thresholds.unknownRatioThreshold

        val isBackground = noBest || lowEnergy || suppressedByMode
        val isUnknown = !isBackground && (distanceUnknown || ambiguousUnknown)
        val outputLabel =
            when {
                isBackground -> "background"
                isUnknown -> "unknown"
                else -> best.label
            }

        val confidence = computeConfidence(best?.distance ?: 1f, second?.distance, effectiveDistanceThreshold)
        val tier = confidenceTier(confidence, thresholds.confidenceTiers)
        val speechPitchRequired = outputLabel == "speech" && !isUnknown && !isBackground
        val speechPitch =
            if (speechPitchRequired) {
                pitchEstimator.estimate(preprocessedWindow, preprocessing.sampleRateHz)
            } else {
                null
            }

        val raw =
            InferenceResult(
                label = outputLabel,
                distance = best?.distance ?: 1f,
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

    private fun inferFromAudioSetAndPersonalization(
        preprocessedWindow: FloatArray,
        embedding: FloatArray,
        audioSetScores: FloatArray,
        lowEnergy: Boolean,
        effectiveDistanceThreshold: Float,
        modeDistanceDelta: Float,
        suppressedClasses: Set<String>,
    ): InferenceResult {
        val scored = YamnetAudioSetScorer.score(audioSetScores)
        val mergedCandidates = scored.foregroundCandidates.associateBy { it.label }.toMutableMap()

        // Allow user-recorded personalized & custom prototypes to compete or override built-in AudioSet labels
        if (prototypeScorer.hasPersonalizedPrototypes()) {
            val personalized = prototypeScorer.scorePersonalized(embedding, topN)
            val personalizedCutoff = (effectiveDistanceThreshold * 0.75f).coerceAtLeast(0.35f)
            for (cand in personalized) {
                if (cand.distance <= personalizedCutoff) {
                    val protoConf = computeConfidence(cand.distance, null, effectiveDistanceThreshold)
                    val existing = mergedCandidates[cand.label]
                    if (existing == null || protoConf > existing.confidence) {
                        mergedCandidates[cand.label] = cand.copy(confidence = protoConf)
                    }
                }
            }
        }

        val ranked = mergedCandidates.values
            .sortedByDescending { it.confidence }
            .take(topN)
        val best = ranked.firstOrNull()

        // Stricter modes (negative distanceThresholdDelta) gently raise the foreground activation bar
        val fgThreshold = (0.22f + (-modeDistanceDelta).coerceAtLeast(0f) * 0.75f).coerceIn(0.20f, 0.35f)
        val bestConf = best?.confidence ?: 0f
        val outOfScopeDominates =
            scored.maxOutOfScopeProb > bestConf * 1.5f && bestConf < 0.45f
        val fgAccepted = best != null && bestConf >= fgThreshold && !outOfScopeDominates
        val suppressedByMode = fgAccepted && best!!.label in suppressedClasses
        val isBackground = lowEnergy || suppressedByMode || (!fgAccepted && scored.backgroundProb >= 0.25f && scored.backgroundProb >= scored.maxOutOfScopeProb * 0.5f)
        val isUnknown = !isBackground && !fgAccepted

        val outputLabel =
            when {
                isBackground -> "background"
                isUnknown -> "unknown"
                else -> best!!.label
            }
        val outputDistance =
            when {
                isBackground -> (2f * (1f - scored.backgroundProb)).coerceIn(0f, 2f)
                else -> best?.distance ?: 2f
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
                pitchEstimator.estimate(preprocessedWindow, preprocessing.sampleRateHz)
            } else {
                null
            }

        val raw =
            InferenceResult(
                label = outputLabel,
                distance = outputDistance,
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
        if (windowPcmFloat32.size <= preprocessing.windowSamples) {
            val preprocessed = preprocessor.prepareWindow(windowPcmFloat32)
            return l2NormalizeInPlace(embeddingExtractor.extractEmbedding(preprocessed).copyOf())
        }

        val tempSegmenter = AudioWindowSegmenter(preprocessing.windowSamples, preprocessing.hopSamples)
        val patches = tempSegmenter.append(windowPcmFloat32)
        if (patches.isEmpty()) {
            val preprocessed = preprocessor.prepareWindow(windowPcmFloat32)
            return l2NormalizeInPlace(embeddingExtractor.extractEmbedding(preprocessed).copyOf())
        }

        var accumulated: FloatArray? = null
        var count = 0
        for (patch in patches) {
            val preprocessed = preprocessor.prepareWindow(patch)
            val emb = l2NormalizeInPlace(embeddingExtractor.extractEmbedding(preprocessed).copyOf())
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

        val preprocessed = preprocessor.prepareWindow(windowPcmFloat32)
        return l2NormalizeInPlace(embeddingExtractor.extractEmbedding(preprocessed).copyOf())
    }

    override fun updatePrototype(label: String, embedding: FloatArray) {
        prototypeScorer.updatePrototype(label, l2NormalizeInPlace(embedding.copyOf()))
    }

    override fun resetPrototype(label: String) {
        prototypeScorer.resetPrototype(label)
    }

    private fun computeConfidence(distance: Float, secondDistance: Float?, threshold: Float): Float {
        val boundedThreshold = threshold.coerceAtLeast(1e-6f)
        val ratio = (distance / boundedThreshold).coerceIn(0f, 1.5f)
        // Smooth quadratic proximity over [0, threshold] prevents unit-sphere matches (d^2 ~ 0.30-0.55)
        // from collapsing into artificially low linear scores, while penalizing ambiguous runners-up.
        val proximity = (1f - 0.5f * ratio * ratio).coerceIn(0f, 1f)
        val marginFactor =
            if (secondDistance != null && secondDistance > 1e-6f) {
                val ambiguity = (distance / secondDistance).coerceIn(0f, 1f)
                (1f - 0.35f * ambiguity * ambiguity).coerceIn(0.5f, 1f)
            } else {
                1f
            }
        return (proximity * marginFactor).coerceIn(0f, 1f)
    }

    private fun confidenceTier(confidence: Float, tiers: ConfidenceTiers): String {
        return when {
            confidence >= tiers.high -> "high"
            confidence >= tiers.medium -> "medium"
            else -> "low"
        }
    }
}

internal data class AudioSetGroupScoreResult(
    val foregroundCandidates: List<Candidate>,
    val backgroundProb: Float,
    val maxOutOfScopeProb: Float,
)

internal object YamnetAudioSetScorer {
    private data class WeightedIndex(val index: Int, val weight: Float)

    private val foregroundGroups: Map<String, List<WeightedIndex>> =
        mapOf(
            "fire_alarm" to listOf(
                WeightedIndex(393, 1.00f), // Smoke detector, smoke alarm
                WeightedIndex(394, 1.00f), // Fire alarm
                WeightedIndex(390, 0.95f), // Siren
                WeightedIndex(391, 0.95f), // Civil defense siren
                WeightedIndex(319, 0.95f), // Fire engine, fire truck (siren)
                WeightedIndex(317, 0.90f), // Police car (siren)
                WeightedIndex(318, 0.90f), // Ambulance (siren)
                WeightedIndex(304, 0.85f), // Car alarm
                WeightedIndex(392, 0.85f), // Buzzer
            ),
            "clock_alarm" to listOf(
                WeightedIndex(389, 1.00f), // Alarm clock
                WeightedIndex(384, 0.90f), // Telephone bell ringing
                WeightedIndex(385, 0.85f), // Ringtone
                WeightedIndex(475, 0.72f), // Beep, bleep
                WeightedIndex(382, 0.70f), // Alarm (parent tag, lower weight so specific fire/smoke alarms win)
            ),
            "door_knock" to listOf(
                WeightedIndex(353, 1.00f), // Knock
                WeightedIndex(354, 0.85f), // Tap
                WeightedIndex(454, 0.70f), // Thump, thud
            ),
            "doorbell" to listOf(
                WeightedIndex(349, 1.00f), // Doorbell
                WeightedIndex(350, 1.00f), // Ding-dong
                WeightedIndex(195, 0.85f), // Bell
                WeightedIndex(200, 0.85f), // Chime
                WeightedIndex(477, 0.85f), // Ding
                WeightedIndex(198, 0.80f), // Bicycle bell
                WeightedIndex(196, 0.75f), // Church bell
                WeightedIndex(197, 0.75f), // Jingle bell
            ),
            "crying_baby" to listOf(
                WeightedIndex(20, 1.00f), // Baby cry, infant cry
                WeightedIndex(19, 0.95f), // Crying, sobbing
                WeightedIndex(21, 0.80f), // Whimper
                WeightedIndex(22, 0.75f), // Wail, moan
            ),
            "water_running" to listOf(
                WeightedIndex(364, 1.00f), // Water tap, faucet
                WeightedIndex(365, 1.00f), // Sink (filling or washing)
                WeightedIndex(366, 1.00f), // Bathtub (filling or washing)
                WeightedIndex(282, 0.90f), // Water
                WeightedIndex(443, 0.90f), // Pour
                WeightedIndex(444, 0.90f), // Trickle, dribble
                WeightedIndex(445, 0.90f), // Gush
                WeightedIndex(446, 0.90f), // Fill (with liquid)
                WeightedIndex(286, 0.85f), // Stream
                WeightedIndex(287, 0.85f), // Waterfall
                WeightedIndex(439, 0.85f), // Splash, splatter
                WeightedIndex(438, 0.80f), // Liquid
                WeightedIndex(442, 0.80f), // Drip
            ),
            "dog_barking" to listOf(
                WeightedIndex(70, 1.00f), // Bark
                WeightedIndex(73, 1.00f), // Bow-wow
                WeightedIndex(69, 0.95f), // Dog
                WeightedIndex(71, 0.90f), // Yip
                WeightedIndex(72, 0.85f), // Howl
                WeightedIndex(74, 0.85f), // Growling
                WeightedIndex(75, 0.85f), // Whimper (dog)
                WeightedIndex(117, 0.80f), // Canidae, dogs, wolves
            ),
            "door_wood_creaking" to listOf(
                WeightedIndex(480, 1.00f), // Creak
                WeightedIndex(351, 0.95f), // Sliding door
                WeightedIndex(352, 0.85f), // Slam
                WeightedIndex(355, 0.85f), // Squeak
                WeightedIndex(348, 0.65f), // Door (parent tag, lower weight so Knock/Doorbell win)
            ),
            "speech" to listOf(
                WeightedIndex(0, 1.00f), // Speech
                WeightedIndex(1, 1.00f), // Child speech, kid speaking
                WeightedIndex(2, 1.00f), // Conversation
                WeightedIndex(3, 0.95f), // Narration, monologue
                WeightedIndex(5, 0.95f), // Speech synthesizer
                WeightedIndex(4, 0.90f), // Babbling
                WeightedIndex(6, 0.90f), // Shout
                WeightedIndex(10, 0.90f), // Children shouting
                WeightedIndex(12, 0.90f), // Whispering
                WeightedIndex(9, 0.85f), // Yell
                WeightedIndex(63, 0.85f), // Chatter
                WeightedIndex(65, 0.85f), // Hubbub, speech noise, speech babble
            ),
        )

    private val backgroundGroup: List<WeightedIndex> =
        listOf(
            WeightedIndex(494, 1.00f), // Silence
            WeightedIndex(507, 1.00f), // Noise
            WeightedIndex(508, 1.00f), // Environmental noise
            WeightedIndex(514, 1.00f), // White noise
            WeightedIndex(515, 1.00f), // Pink noise
            WeightedIndex(509, 0.95f), // Static
            WeightedIndex(510, 0.95f), // Mains hum
            WeightedIndex(490, 0.90f), // Hum
            WeightedIndex(406, 0.90f), // Mechanical fan
            WeightedIndex(407, 0.90f), // Air conditioning
            WeightedIndex(500, 0.85f), // Inside, small room
            WeightedIndex(501, 0.85f), // Inside, large room or hall
            WeightedIndex(502, 0.85f), // Inside, public space
            WeightedIndex(503, 0.80f), // Outside, urban or manmade
            WeightedIndex(504, 0.80f), // Outside, rural or natural
        )

    private val mappedMask: BooleanArray =
        BooleanArray(YAMNET_AUDIOSET_NUM_CLASSES).apply {
            for (entries in foregroundGroups.values) {
                for (entry in entries) {
                    if (entry.index in indices) this[entry.index] = true
                }
            }
            for (entry in backgroundGroup) {
                if (entry.index in indices) this[entry.index] = true
            }
        }

    fun score(audioSetScores: FloatArray): AudioSetGroupScoreResult {
        val candidates = ArrayList<Candidate>(foregroundGroups.size)
        for ((slug, entries) in foregroundGroups) {
            var p1 = 0f
            var p2 = 0f
            for (entry in entries) {
                if (entry.index >= audioSetScores.size) continue
                val weighted = (audioSetScores[entry.index] * entry.weight).coerceIn(0f, 1f)
                if (weighted >= p1) {
                    p2 = p1
                    p1 = weighted
                } else if (weighted > p2) {
                    p2 = weighted
                }
            }
            val combined = (1f - (1f - p1) * (1f - 0.5f * p2)).coerceIn(0f, 1f)
            candidates.add(
                Candidate(
                    label = slug,
                    distance = (2f * (1f - combined)).coerceIn(0f, 2f),
                    confidence = combined,
                ),
            )
        }

        var bgProb = 0f
        for (entry in backgroundGroup) {
            if (entry.index >= audioSetScores.size) continue
            val weighted = (audioSetScores[entry.index] * entry.weight).coerceIn(0f, 1f)
            if (weighted > bgProb) {
                bgProb = weighted
            }
        }

        var maxOther = 0f
        val limit = minOf(audioSetScores.size, mappedMask.size)
        for (index in 0 until limit) {
            if (!mappedMask[index]) {
                val p = audioSetScores[index]
                if (p > maxOther) {
                    maxOther = p
                }
            }
        }

        return AudioSetGroupScoreResult(
            foregroundCandidates = candidates.sortedByDescending { it.confidence },
            backgroundProb = bgProb,
            maxOutOfScopeProb = maxOther,
        )
    }
}

private val Mode.key: String
    get() =
        when (this) {
            Mode.GENERAL -> "general"
            Mode.FOCUS -> "focus"
            Mode.SLEEP -> "sleep"
        }
