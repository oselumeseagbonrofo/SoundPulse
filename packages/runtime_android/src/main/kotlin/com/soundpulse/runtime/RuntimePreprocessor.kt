package com.soundpulse.runtime

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sqrt

class RuntimePreprocessor(
    private val config: PreprocessingConfig,
) {
    fun prepareWindow(windowPcmFloat32: FloatArray): FloatArray {
        return fitToWindow(windowPcmFloat32, config.windowSamples)
    }

    fun loudnessDbfs(windowPcmFloat32: FloatArray): Float {
        if (windowPcmFloat32.isEmpty()) {
            return -120f
        }

        var sumSquares = 0.0
        for (sample in windowPcmFloat32) {
            sumSquares += sample * sample
        }
        val rms = sqrt(sumSquares / windowPcmFloat32.size.toDouble())
        return (20.0 * ln(max(rms, 1e-8)) / ln(10.0)).toFloat()
    }

    fun normalizeGainBounded(
        windowPcmFloat32: FloatArray,
        targetRms: Float = 0.10f,
        maxGain: Float = 16.0f,
        peakLimit: Float = 0.95f,
    ): FloatArray {
        if (windowPcmFloat32.isEmpty()) {
            return windowPcmFloat32
        }

        var sumSquares = 0.0
        var peak = 0f
        for (sample in windowPcmFloat32) {
            val absSample = abs(sample)
            if (absSample > peak) {
                peak = absSample
            }
            sumSquares += sample.toDouble() * sample.toDouble()
        }
        val rms = sqrt(sumSquares / windowPcmFloat32.size.toDouble()).toFloat()
        if (rms < 1e-6f || peak < 1e-6f) {
            return windowPcmFloat32
        }

        var gain = (targetRms / rms).coerceIn(1.0f, maxGain)
        if (peak * gain > peakLimit) {
            gain = (peakLimit / peak).coerceAtLeast(1.0f)
        }
        if (gain <= 1.001f) {
            return windowPcmFloat32
        }

        return FloatArray(windowPcmFloat32.size) { index ->
            (windowPcmFloat32[index] * gain).coerceIn(-1.0f, 1.0f)
        }
    }

    private fun fitToWindow(input: FloatArray, targetSize: Int): FloatArray {
        if (input.size == targetSize) {
            return input.copyOf()
        }

        val output = FloatArray(targetSize)
        val copySize = input.size.coerceAtMost(targetSize)
        for (index in 0 until copySize) {
            output[index] = input[index]
        }
        return output
    }
}
