package com.soundpulse.runtime

import kotlin.math.exp
import kotlin.math.max

data class CalibratedScoreResult(
    val foregroundCandidates: List<Candidate>,
    val backgroundProb: Float,
    val unknownProb: Float,
)

class PrototypeScorer(
    multiPrototypes: Map<String, List<FloatArray>>,
    private val embeddingMean: FloatArray? = null,
    private val embeddingStd: FloatArray? = null,
) {
    constructor(prototypes: Map<String, FloatArray>) : this(
        multiPrototypes = prototypes.mapValues { listOf(it.value) },
        embeddingMean = null,
        embeddingStd = null,
    )

    private val originalPrototypes: Map<String, List<FloatArray>>
    private val prototypes: MutableMap<String, List<FloatArray>>
    private val personalizedLabels: MutableSet<String> = mutableSetOf()

    init {
        require(multiPrototypes.isNotEmpty() && multiPrototypes.values.any { it.isNotEmpty() }) {
            "prototypes cannot be empty"
        }
        originalPrototypes =
            multiPrototypes.mapValues { (_, list) ->
                list.map { vec -> l2NormalizeInPlace(vec.copyOf()) }
            }
        prototypes =
            originalPrototypes
                .mapValues { (_, list) -> list.map { it.copyOf() } }
                .toMutableMap()
    }

    fun hasPersonalizedPrototypes(): Boolean = personalizedLabels.isNotEmpty()

    fun transformEmbedding(rawEmbedding: FloatArray): FloatArray {
        val transformed = rawEmbedding.copyOf()
        val mean = embeddingMean
        if (mean != null) {
            val len = minOf(transformed.size, mean.size)
            for (i in 0 until len) {
                transformed[i] -= mean[i]
            }
        }
        val std = embeddingStd
        if (std != null) {
            val len = minOf(transformed.size, std.size)
            for (i in 0 until len) {
                transformed[i] /= max(std[i], 1e-3f)
            }
        }
        return l2NormalizeInPlace(transformed)
    }

    fun updatePrototype(label: String, embedding: FloatArray) {
        require(label.isNotBlank()) { "label cannot be blank" }
        require(embedding.isNotEmpty()) { "prototype embedding cannot be empty" }
        val centeredUserProto = transformEmbedding(embedding)
        val builtIns = originalPrototypes[label].orEmpty().map { it.copyOf() }
        prototypes[label] = listOf(centeredUserProto) + builtIns
        personalizedLabels.add(label)
    }

    fun resetPrototype(label: String) {
        personalizedLabels.remove(label)
        val original = originalPrototypes[label]
        if (original != null) {
            prototypes[label] = original.map { it.copyOf() }
        } else {
            prototypes.remove(label)
        }
    }

    fun scoreCalibrated(
        rawEmbedding: FloatArray,
        temperature: Float = 0.10f,
        unknownLogitThreshold: Float = 0.30f,
        topN: Int = 3,
    ): CalibratedScoreResult {
        require(topN > 0) { "topN must be > 0" }
        val z = transformEmbedding(rawEmbedding)
        val safeTemp = max(temperature, 1e-3f)

        val fgEntries = ArrayList<Triple<String, Float, Float>>(prototypes.size)
        var bgCos: Float? = null

        for ((label, subList) in prototypes) {
            if (subList.isEmpty()) continue
            var bestCos = -1f
            var bestSqDist = Float.MAX_VALUE
            for (proto in subList) {
                val cos = cosine(z, proto)
                val sqDist = squaredL2(z, proto)
                if (cos > bestCos) {
                    bestCos = cos
                }
                if (sqDist < bestSqDist) {
                    bestSqDist = sqDist
                }
            }
            if (label == "background") {
                bgCos = bestCos
            } else {
                fgEntries.add(Triple(label, bestCos, bestSqDist))
            }
        }

        // Build shared softmax over: foreground classes + optional background + unknown catch-all bar
        val totalBuckets = fgEntries.size + (if (bgCos != null) 1 else 0) + 1
        val logits = DoubleArray(totalBuckets)
        var maxLogit = Double.NEGATIVE_INFINITY
        for (i in fgEntries.indices) {
            val l = fgEntries[i].second.toDouble() / safeTemp.toDouble()
            logits[i] = l
            if (l > maxLogit) maxLogit = l
        }
        val bgIdx = if (bgCos != null) fgEntries.size else -1
        if (bgIdx >= 0) {
            val l = bgCos!!.toDouble() / safeTemp.toDouble()
            logits[bgIdx] = l
            if (l > maxLogit) maxLogit = l
        }
        val unkIdx = totalBuckets - 1
        val unkLogit = unknownLogitThreshold.toDouble() / safeTemp.toDouble()
        logits[unkIdx] = unkLogit
        if (unkLogit > maxLogit) maxLogit = unkLogit

        val exps = DoubleArray(totalBuckets)
        var sumExp = 0.0
        for (i in 0 until totalBuckets) {
            val e = exp(logits[i] - maxLogit)
            exps[i] = e
            sumExp += e
        }
        val invSum = if (sumExp > 0.0) 1.0 / sumExp else 0.0

        val candidates = ArrayList<Candidate>(fgEntries.size)
        for (i in fgEntries.indices) {
            val (label, _, sqDist) = fgEntries[i]
            val prob = (exps[i] * invSum).toFloat().coerceIn(0f, 1f)
            candidates.add(
                Candidate(
                    label = label,
                    distance = sqDist,
                    confidence = prob,
                ),
            )
        }

        val rankedFg =
            candidates
                .sortedWith(compareByDescending<Candidate> { it.confidence }.thenBy { it.distance })
                .take(topN)

        val bgProb = if (bgIdx >= 0) (exps[bgIdx] * invSum).toFloat().coerceIn(0f, 1f) else 0f
        val unkProb = (exps[unkIdx] * invSum).toFloat().coerceIn(0f, 1f)

        return CalibratedScoreResult(
            foregroundCandidates = rankedFg,
            backgroundProb = bgProb,
            unknownProb = unkProb,
        )
    }

    fun score(embedding: FloatArray, topN: Int): List<Candidate> {
        return scoreCalibrated(
            rawEmbedding = embedding,
            temperature = 0.12f,
            unknownLogitThreshold = 0.25f,
            topN = topN,
        ).foregroundCandidates
    }

    private fun cosine(left: FloatArray, right: FloatArray): Float {
        val length = left.size.coerceAtMost(right.size)
        if (length == 0) return -1f
        var dot = 0f
        for (index in 0 until length) {
            dot += left[index] * right[index]
        }
        return dot.coerceIn(-1f, 1f)
    }

    private fun squaredL2(left: FloatArray, right: FloatArray): Float {
        val length = left.size.coerceAtMost(right.size)
        if (length == 0) return Float.MAX_VALUE
        var sum = 0f
        for (index in 0 until length) {
            val delta = left[index] - right[index]
            sum += delta * delta
        }
        return sum
    }
}
