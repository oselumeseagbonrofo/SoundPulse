package com.soundpulse.runtime

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

internal fun l2NormalizeInPlace(vector: FloatArray): FloatArray {
    var sumSquares = 0.0
    for (v in vector) {
        sumSquares += v.toDouble() * v.toDouble()
    }
    val norm = sqrt(sumSquares).toFloat()
    if (norm <= 1e-12f) {
        return vector
    }
    for (i in vector.indices) {
        vector[i] /= norm
    }
    return vector
}

internal const val YAMNET_NATIVE_WINDOW_SAMPLES = 15_360
internal const val YAMNET_AUDIOSET_NUM_CLASSES = 521

data class EmbeddingInferenceOutput(
    val embedding: FloatArray,
    val audioSetScores: FloatArray? = null,
)

enum class RuntimeBackbone {
    TINY_CNN,
    YAMNET,
}

interface EmbeddingExtractor {
    fun extractEmbedding(preprocessedWindow: FloatArray): FloatArray

    fun extractWithScores(preprocessedWindow: FloatArray): EmbeddingInferenceOutput =
        EmbeddingInferenceOutput(embedding = extractEmbedding(preprocessedWindow), audioSetScores = null)
}

class MultiBackboneEmbeddingExtractor(
    private val tinyCnnExtractor: EmbeddingExtractor,
    private val yamnetExtractor: EmbeddingExtractor,
    private var activeBackbone: RuntimeBackbone = RuntimeBackbone.TINY_CNN,
) : EmbeddingExtractor {
    fun setActiveBackbone(backbone: RuntimeBackbone) {
        activeBackbone = backbone
    }

    override fun extractEmbedding(preprocessedWindow: FloatArray): FloatArray {
        return when (activeBackbone) {
            RuntimeBackbone.TINY_CNN -> tinyCnnExtractor.extractEmbedding(preprocessedWindow)
            RuntimeBackbone.YAMNET -> yamnetExtractor.extractEmbedding(preprocessedWindow)
        }
    }

    override fun extractWithScores(preprocessedWindow: FloatArray): EmbeddingInferenceOutput {
        return when (activeBackbone) {
            RuntimeBackbone.TINY_CNN -> tinyCnnExtractor.extractWithScores(preprocessedWindow)
            RuntimeBackbone.YAMNET -> yamnetExtractor.extractWithScores(preprocessedWindow)
        }
    }
}

interface LiteRtInterpreter {
    fun run(input: Any, output: Any)
    fun getInputShape(): IntArray

    fun runWithAudioSetScores(input: Any, embeddingOutput: FloatArray): FloatArray? {
        run(input, embeddingOutput)
        return null
    }
}

object LiteRtModelLoader {
    fun loadInterpreter(modelFile: File): LiteRtInterpreter {
        require(modelFile.exists()) { "LiteRT model file not found: ${modelFile.path}" }
        val modelBytes = modelFile.readBytes()
        return ReflectionLiteRtInterpreter(modelBytes)
    }
}

class LiteRtEmbeddingExtractor(
    private val interpreter: LiteRtInterpreter,
    private val embeddingDim: Int,
) : EmbeddingExtractor {
    private fun prepareYamnetWindow(preprocessedWindow: FloatArray): FloatArray {
        // YAMNet's internal framing is 0.96s (15,360 samples at 16 kHz).
        // Passing 16,000 samples produces a second frame that is 46% zero-padded silence
        // (whose YAMNet embedding norm is ~68 vs ~5-12 for real audio) and triggers a dynamic
        // [2, 1024] vs [1, 1024] output tensor shape mismatch. Center-slicing to 15,360 samples
        // yields exactly one clean, unpadded [1, 1024] + [1, 521] frame.
        if (preprocessedWindow.size <= YAMNET_NATIVE_WINDOW_SAMPLES) {
            return preprocessedWindow
        }
        val start = (preprocessedWindow.size - YAMNET_NATIVE_WINDOW_SAMPLES) / 2
        return preprocessedWindow.copyOfRange(start, start + YAMNET_NATIVE_WINDOW_SAMPLES)
    }

    override fun extractEmbedding(preprocessedWindow: FloatArray): FloatArray {
        val output = FloatArray(embeddingDim)
        interpreter.run(prepareYamnetWindow(preprocessedWindow), output)
        return l2NormalizeInPlace(output)
    }

    override fun extractWithScores(preprocessedWindow: FloatArray): EmbeddingInferenceOutput {
        val output = FloatArray(embeddingDim)
        val audioSetScores = interpreter.runWithAudioSetScores(prepareYamnetWindow(preprocessedWindow), output)
        return EmbeddingInferenceOutput(
            embedding = l2NormalizeInPlace(output),
            audioSetScores = audioSetScores,
        )
    }
}

class TinyCnnEmbeddingExtractor(
    private val interpreter: LiteRtInterpreter,
    preprocessing: PreprocessingConfig,
    private val embeddingDim: Int,
) : EmbeddingExtractor {
    private val featureBuilder: TinyCnnFeatureBuilder

    init {
        val shape = interpreter.getInputShape()
        val height = if (shape.size >= 3) shape[1] else 96
        val width = if (shape.size >= 3) shape[2] else 101
        val channels = if (shape.size >= 4) shape[3] else 1
        featureBuilder = TinyCnnFeatureBuilder(
            config = preprocessing,
            imageHeight = height,
            imageWidth = width,
            imageChannels = channels
        )
    }

    override fun extractEmbedding(preprocessedWindow: FloatArray): FloatArray {
        val output = FloatArray(embeddingDim)
        interpreter.run(featureBuilder.buildImageTensor(preprocessedWindow), output)
        return l2NormalizeInPlace(output)
    }
}

private class ReflectionLiteRtInterpreter(
    modelBytes: ByteArray,
) : LiteRtInterpreter {
    private val interpreterClass: Class<*>
    private val interpreterInstance: Any
    private val runMethod: java.lang.reflect.Method
    private val runMultipleMethod: java.lang.reflect.Method
    private val getInputTensorMethod: java.lang.reflect.Method
    private val getOutputTensorMethod: java.lang.reflect.Method
    private val getOutputTensorCountMethod: java.lang.reflect.Method
    private val resizeInputMethod: java.lang.reflect.Method
    private val allocateTensorsMethod: java.lang.reflect.Method
    private val tensorClass: Class<*>
    private val shapeMethod: java.lang.reflect.Method

    private var lastInputSize: Int = -1

    init {
        interpreterClass = Class.forName("org.tensorflow.lite.Interpreter")
        val buffer =
            ByteBuffer
                .allocateDirect(modelBytes.size)
                .order(ByteOrder.nativeOrder())
        buffer.put(modelBytes)
        buffer.rewind()

        val constructor = interpreterClass.getConstructor(ByteBuffer::class.java)
        interpreterInstance = constructor.newInstance(buffer)
        runMethod = interpreterClass.getMethod("run", Any::class.java, Any::class.java)
        runMultipleMethod = interpreterClass.getMethod(
            "runForMultipleInputsOutputs",
            Array<Any>::class.java,
            Map::class.java,
        )

        getInputTensorMethod = interpreterClass.getMethod("getInputTensor", Int::class.javaPrimitiveType)
        getOutputTensorMethod = interpreterClass.getMethod("getOutputTensor", Int::class.javaPrimitiveType)
        getOutputTensorCountMethod = interpreterClass.getMethod("getOutputTensorCount")
        resizeInputMethod = interpreterClass.getMethod("resizeInput", Int::class.javaPrimitiveType, IntArray::class.java)
        allocateTensorsMethod = interpreterClass.getMethod("allocateTensors")
        tensorClass = Class.forName("org.tensorflow.lite.Tensor")
        shapeMethod = tensorClass.getMethod("shape")
    }

    override fun getInputShape(): IntArray {
        val inputTensor = getInputTensorMethod.invoke(interpreterInstance, 0)
        return shapeMethod.invoke(inputTensor) as IntArray
    }

    private fun prepareDynamicWaveformInput(input: Any) {
        val inputTensor = getInputTensorMethod.invoke(interpreterInstance, 0)
        val inputShape = shapeMethod.invoke(inputTensor) as IntArray

        if (input is FloatArray && inputShape.size == 1) {
            val currentShapeVal = inputShape[0]
            if (input.size != currentShapeVal || input.size != lastInputSize) {
                resizeInputMethod.invoke(interpreterInstance, 0, intArrayOf(input.size))
                allocateTensorsMethod.invoke(interpreterInstance)
                lastInputSize = input.size
            }
        }
    }

    private fun poolNormalizedFrames(frames: Array<FloatArray>, target: FloatArray) {
        val numFrames = frames.size
        if (numFrames <= 0) return
        for (i in 0 until numFrames) {
            l2NormalizeInPlace(frames[i])
        }
        val dim = minOf(frames[0].size, target.size)
        for (j in 0 until dim) {
            var sum = 0f
            for (i in 0 until numFrames) {
                sum += frames[i][j]
            }
            target[j] = sum / numFrames
        }
        l2NormalizeInPlace(target)
    }

    override fun run(input: Any, output: Any) {
        prepareDynamicWaveformInput(input)

        val outputTensor = getOutputTensorMethod.invoke(interpreterInstance, 0)
        val outputShape = shapeMethod.invoke(outputTensor) as IntArray

        if (outputShape.size == 2) {
            val numFrames = outputShape[0]
            val embeddingDim = outputShape[1]
            val tempOutput = Array(numFrames) { FloatArray(embeddingDim) }

            runMethod.invoke(interpreterInstance, input, tempOutput)
            poolNormalizedFrames(tempOutput, output as FloatArray)
        } else {
            runMethod.invoke(interpreterInstance, input, output)
            if (output is FloatArray) {
                l2NormalizeInPlace(output)
            }
        }
    }

    override fun runWithAudioSetScores(input: Any, embeddingOutput: FloatArray): FloatArray? {
        prepareDynamicWaveformInput(input)

        val outputCount = getOutputTensorCountMethod.invoke(interpreterInstance) as Int
        var embeddingIndex = -1
        var embeddingShape: IntArray? = null
        var scoresIndex = -1
        var scoresShape: IntArray? = null

        for (index in 0 until outputCount) {
            val tensor = getOutputTensorMethod.invoke(interpreterInstance, index)
            val shape = shapeMethod.invoke(tensor) as IntArray
            if (shape.size == 2 && shape[1] == embeddingOutput.size && embeddingIndex == -1) {
                embeddingIndex = index
                embeddingShape = shape
            } else if (shape.size == 2 && shape[1] == YAMNET_AUDIOSET_NUM_CLASSES && scoresIndex == -1) {
                scoresIndex = index
                scoresShape = shape
            }
        }

        if (embeddingIndex < 0 || scoresIndex < 0 || embeddingShape == null || scoresShape == null) {
            run(input, embeddingOutput)
            return null
        }

        val embFrames = Array(embeddingShape[0]) { FloatArray(embeddingShape[1]) }
        val scoreFrames = Array(scoresShape[0]) { FloatArray(scoresShape[1]) }
        val outputs = HashMap<Int, Any>(2)
        outputs[embeddingIndex] = embFrames
        outputs[scoresIndex] = scoreFrames

        runMultipleMethod.invoke(interpreterInstance, arrayOf(input), outputs)

        poolNormalizedFrames(embFrames, embeddingOutput)

        val meanScores = FloatArray(YAMNET_AUDIOSET_NUM_CLASSES)
        val numScoreFrames = scoreFrames.size
        if (numScoreFrames > 0) {
            for (c in 0 until YAMNET_AUDIOSET_NUM_CLASSES) {
                var sum = 0f
                for (f in 0 until numScoreFrames) {
                    sum += scoreFrames[f][c]
                }
                meanScores[c] = sum / numScoreFrames
            }
        }
        return meanScores
    }
}
