package com.soundpulse.runtime

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin

/**
 * Builds [1, 64, 101] float32 log-mel spectrogram matching torchaudio
 * MelSpectrogram(sr=16000, n_fft=512, win_length=512, hop_length=160, n_mels=64, f_min=0, f_max=8000, center=True)
 * + AmplitudeToDB(top_db=120).
 */
class CedTinyFeatureBuilder(
    private val sampleRateHz: Int = 16_000,
    private val windowSamples: Int = 16_000,
    private val nFft: Int = 512,
    private val hopLength: Int = 160,
    private val nMels: Int = 64,
    private val topDb: Float = 120f,
) {
    private val padSize = nFft / 2
    private val fftBins = nFft / 2 + 1
    private val frameCount = 1 + windowSamples / hopLength // 101 frames for 16000 samples
    private val hannWindow = DoubleArray(nFft) { i -> 0.5 - 0.5 * cos(2.0 * PI * i.toDouble() / nFft.toDouble()) }
    private val melFilterBank = buildHtkMelFilterBank()
    private val bitReverse: IntArray = run {
        val bits = Integer.numberOfTrailingZeros(nFft)
        IntArray(nFft) { idx ->
            var rev = 0
            var x = idx
            for (b in 0 until bits) {
                rev = (rev shl 1) or (x and 1)
                x = x ushr 1
            }
            rev
        }
    }

    fun buildMelTensor(windowPcmFloat32: FloatArray): Array<Array<FloatArray>> {
        val fitted = FloatArray(windowSamples)
        val copyLen = min(windowPcmFloat32.size, windowSamples)
        System.arraycopy(windowPcmFloat32, 0, fitted, 0, copyLen)

        // Reflect padding (256 on each side) matching torchaudio center=True
        val padded = DoubleArray(windowSamples + 2 * padSize)
        for (i in 0 until padSize) {
            padded[i] = fitted[padSize - i].toDouble()
            padded[padSize + windowSamples + i] = fitted[windowSamples - 2 - i].toDouble()
        }
        for (i in 0 until windowSamples) {
            padded[padSize + i] = fitted[i].toDouble()
        }

        val realBuf = DoubleArray(nFft)
        val imagBuf = DoubleArray(nFft)
        val power = FloatArray(fftBins)
        val melDb = Array(nMels) { FloatArray(frameCount) }
        var maxDb = Float.NEGATIVE_INFINITY

        for (t in 0 until frameCount) {
            val start = t * hopLength
            for (i in 0 until nFft) {
                realBuf[i] = padded[start + i] * hannWindow[i]
                imagBuf[i] = 0.0
            }
            fftInPlace(realBuf, imagBuf)
            for (bin in 0 until fftBins) {
                power[bin] = (realBuf[bin] * realBuf[bin] + imagBuf[bin] * imagBuf[bin]).toFloat()
            }
            for (m in 0 until nMels) {
                var energy = 0.0
                val weights = melFilterBank[m]
                for (bin in 0 until fftBins) {
                    energy += weights[bin] * power[bin]
                }
                val db = (10.0 * log10(max(energy, 1e-10))).toFloat()
                melDb[m][t] = db
                if (db > maxDb) {
                    maxDb = db
                }
            }
        }

        val floorDb = maxDb - topDb
        for (m in 0 until nMels) {
            val row = melDb[m]
            for (t in 0 until frameCount) {
                if (row[t] < floorDb) {
                    row[t] = floorDb
                }
            }
        }
        return arrayOf(melDb)
    }

    private fun fftInPlace(real: DoubleArray, imag: DoubleArray) {
        for (i in 0 until nFft) {
            val j = bitReverse[i]
            if (i < j) {
                val tr = real[i]; real[i] = real[j]; real[j] = tr
                val ti = imag[i]; imag[i] = imag[j]; imag[j] = ti
            }
        }
        var len = 2
        while (len <= nFft) {
            val half = len ushr 1
            val angleStep = -2.0 * PI / len.toDouble()
            val wStepReal = cos(angleStep)
            val wStepImag = sin(angleStep)
            var start = 0
            while (start < nFft) {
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

    private fun buildHtkMelFilterBank(): Array<FloatArray> {
        val allFreqs = DoubleArray(fftBins) { i -> (sampleRateHz / 2.0) * i.toDouble() / (fftBins - 1).toDouble() }
        val mMin = 2595.0 * log10(1.0 + 0.0 / 700.0)
        val mMax = 2595.0 * log10(1.0 + (sampleRateHz / 2.0) / 700.0)
        val fPts = DoubleArray(nMels + 2) { i ->
            val m = mMin + (mMax - mMin) * i.toDouble() / (nMels + 1).toDouble()
            700.0 * (10.0.pow(m / 2595.0) - 1.0)
        }
        return Array(nMels) { m ->
            val lo = fPts[m]
            val cen = fPts[m + 1]
            val hi = fPts[m + 2]
            FloatArray(fftBins) { bin ->
                val f = allFreqs[bin]
                val down = (f - lo) / max(cen - lo, 1e-12)
                val up = (hi - f) / max(hi - cen, 1e-12)
                max(0.0, min(down, up)).toFloat()
            }
        }
    }
}
