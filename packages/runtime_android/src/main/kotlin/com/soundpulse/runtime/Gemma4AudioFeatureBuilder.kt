package com.soundpulse.runtime

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

data class Gemma4AudioFeatures(
    val frames: Array<FloatArray>,
    val mask: BooleanArray,
) {
    val numFrames: Int
        get() = frames.size

    val featureSize: Int
        get() = if (frames.isNotEmpty()) frames[0].size else 128
}

class Gemma4AudioFeatureBuilder {
    companion object {
        const val SAMPLE_RATE_HZ = 16_000
        const val FEATURE_SIZE = 128
        const val FRAME_LENGTH = 320
        const val HOP_LENGTH = 160
        const val FFT_LENGTH = 512
        const val FFT_BINS = FFT_LENGTH / 2 + 1
        const val F_MIN_HZ = 0.0
        const val F_MAX_HZ = 8_000.0
        const val MEL_FLOOR = 0.001
        const val PAD_TO_MULTIPLE_OF = 128
        const val MAX_SAMPLES = 480_000
    }

    private val hannWindow = DoubleArray(FRAME_LENGTH) { n ->
        0.5 - 0.5 * cos(2.0 * PI * n.toDouble() / FRAME_LENGTH.toDouble())
    }
    private val melFilters = buildHtkMelFilterBank()
    private val bitReverse = IntArray(FFT_LENGTH).apply {
        val bits = 9 // log2(512)
        for (i in 0 until FFT_LENGTH) {
            var rev = 0
            var x = i
            for (b in 0 until bits) {
                rev = (rev shl 1) or (x and 1)
                x = x ushr 1
            }
            this[i] = rev
        }
    }

    fun buildFeatures(windowPcmFloat32: FloatArray): Gemma4AudioFeatures {
        val truncatedSize = min(windowPcmFloat32.size, MAX_SAMPLES)
        val rem = truncatedSize % PAD_TO_MULTIPLE_OF
        val rightPad = if (rem == 0) 0 else PAD_TO_MULTIPLE_OF - rem
        val leftPad = FRAME_LENGTH / 2
        val totalLen = leftPad + truncatedSize + rightPad

        val padded = FloatArray(totalLen)
        val paddedMask = BooleanArray(totalLen)
        for (i in 0 until truncatedSize) {
            padded[leftPad + i] = windowPcmFloat32[i]
            paddedMask[leftPad + i] = true
        }

        val frameSizeForUnfold = FRAME_LENGTH + 1
        val numFrames = if (totalLen >= frameSizeForUnfold) ((totalLen - frameSizeForUnfold) / HOP_LENGTH) + 1 else 0
        val frames = Array(numFrames) { FloatArray(FEATURE_SIZE) }
        val mask = BooleanArray(numFrames)

        val real = DoubleArray(FFT_LENGTH)
        val imag = DoubleArray(FFT_LENGTH)
        val mag = DoubleArray(FFT_BINS)

        for (frameIdx in 0 until numFrames) {
            val start = frameIdx * HOP_LENGTH
            val endIdx = start + frameSizeForUnfold - 1
            val valid = paddedMask[endIdx]
            mask[frameIdx] = valid
            if (!valid) {
                continue
            }

            for (n in 0 until FRAME_LENGTH) {
                real[n] = padded[start + n].toDouble() * hannWindow[n]
                imag[n] = 0.0
            }
            for (n in FRAME_LENGTH until FFT_LENGTH) {
                real[n] = 0.0
                imag[n] = 0.0
            }

            fftInPlace(real, imag)

            for (k in 0 until FFT_BINS) {
                mag[k] = sqrt(real[k] * real[k] + imag[k] * imag[k])
            }

            val outFrame = frames[frameIdx]
            for (m in 0 until FEATURE_SIZE) {
                var energy = 0.0
                val filterCol = melFilters[m]
                for (k in 0 until FFT_BINS) {
                    energy += mag[k] * filterCol[k]
                }
                outFrame[m] = ln(energy + MEL_FLOOR).toFloat()
            }
        }

        return Gemma4AudioFeatures(frames = frames, mask = mask)
    }

    private fun fftInPlace(real: DoubleArray, imag: DoubleArray) {
        val n = FFT_LENGTH
        for (i in 0 until n) {
            val j = bitReverse[i]
            if (i < j) {
                val tr = real[i]
                real[i] = real[j]
                real[j] = tr
                val ti = imag[i]
                imag[i] = imag[j]
                imag[j] = ti
            }
        }

        var len = 2
        while (len <= n) {
            val half = len ushr 1
            val angleStep = -2.0 * PI / len.toDouble()
            val wStepReal = cos(angleStep)
            val wStepImag = sin(angleStep)
            var start = 0
            while (start < n) {
                var wReal = 1.0
                var wImag = 0.0
                for (k in 0 until half) {
                    val evenIdx = start + k
                    val oddIdx = evenIdx + half
                    val tReal = wReal * real[oddIdx] - wImag * imag[oddIdx]
                    val tImag = wReal * imag[oddIdx] + wImag * real[oddIdx]
                    real[oddIdx] = real[evenIdx] - tReal
                    imag[oddIdx] = imag[evenIdx] - tImag
                    real[evenIdx] += tReal
                    imag[evenIdx] += tImag
                    val nextWReal = wReal * wStepReal - wImag * wStepImag
                    wImag = wReal * wStepImag + wImag * wStepReal
                    wReal = nextWReal
                }
                start += len
            }
            len = len shl 1
        }
    }

    private fun buildHtkMelFilterBank(): Array<DoubleArray> {
        val fftFreqs = DoubleArray(FFT_BINS) { idx ->
            (SAMPLE_RATE_HZ.toDouble() / 2.0) * idx.toDouble() / (FFT_BINS - 1).toDouble()
        }
        val melMin = hzToMel(F_MIN_HZ)
        val melMax = hzToMel(F_MAX_HZ)
        val hzPts = DoubleArray(FEATURE_SIZE + 2) { idx ->
            melToHz(melMin + (melMax - melMin) * idx.toDouble() / (FEATURE_SIZE + 1).toDouble())
        }

        // Stored as [FEATURE_SIZE][FFT_BINS] for cache-friendly inner loop during dot product.
        return Array(FEATURE_SIZE) { m ->
            val lo = hzPts[m]
            val mid = hzPts[m + 1]
            val hi = hzPts[m + 2]
            DoubleArray(FFT_BINS) { k ->
                val f = fftFreqs[k]
                max(0.0, min((f - lo) / (mid - lo), (hi - f) / (hi - mid)))
            }
        }
    }

    private fun hzToMel(hz: Double): Double = 2595.0 * log10(1.0 + hz / 700.0)

    private fun melToHz(mel: Double): Double = 700.0 * (10.0.pow(mel / 2595.0) - 1.0)
}
