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

enum class RuntimeBackbone {
    TINY_CNN,
    YAMNET,
    EMBEDDING_GEMMA_2,
    CED_TINY,
}

interface EmbeddingExtractor {
    fun extractEmbedding(preprocessedWindow: FloatArray): FloatArray
}

class MultiBackboneEmbeddingExtractor(
    private val tinyCnnExtractor: EmbeddingExtractor,
    private val yamnetExtractor: EmbeddingExtractor,
    private val embeddingGemma2Extractor: EmbeddingExtractor? = null,
    private val cedTinyExtractor: EmbeddingExtractor? = null,
    private var activeBackbone: RuntimeBackbone = RuntimeBackbone.CED_TINY,
) : EmbeddingExtractor {
    fun setActiveBackbone(backbone: RuntimeBackbone) {
        activeBackbone = backbone
    }

    override fun extractEmbedding(preprocessedWindow: FloatArray): FloatArray {
        return when (activeBackbone) {
            RuntimeBackbone.TINY_CNN -> tinyCnnExtractor.extractEmbedding(preprocessedWindow)
            RuntimeBackbone.YAMNET -> yamnetExtractor.extractEmbedding(preprocessedWindow)
            RuntimeBackbone.EMBEDDING_GEMMA_2 ->
                requireNotNull(embeddingGemma2Extractor) { "EmbeddingGemma 2 extractor not configured" }
                    .extractEmbedding(preprocessedWindow)
            RuntimeBackbone.CED_TINY ->
                requireNotNull(cedTinyExtractor) { "CED-Tiny extractor not configured" }
                    .extractEmbedding(preprocessedWindow)
        }
    }
}

interface LiteRtInterpreter {
    fun run(input: Any, output: Any)
    fun getInputShape(): IntArray
}

interface SignatureLiteRtInterpreter : AutoCloseable {
    fun runSignature(
        signatureName: String,
        inputs: Map<String, Any>,
        outputs: Map<String, Any>,
    )

    override fun close() {}
}

object LiteRtModelLoader {
    fun loadInterpreter(modelFile: File): LiteRtInterpreter {
        require(modelFile.exists()) { "LiteRT model file not found: ${modelFile.path}" }
        val modelBytes = modelFile.readBytes()
        return ReflectionLiteRtInterpreter(modelBytes)
    }

    fun loadSignatureInterpreter(
        modelFile: File,
        numThreads: Int = 4,
    ): SignatureLiteRtInterpreter {
        require(modelFile.exists()) { "LiteRT model file not found: ${modelFile.path}" }
        return ReflectionSignatureLiteRtInterpreter(modelFile, numThreads)
    }
}

class LiteRtEmbeddingExtractor(
    private val interpreter: LiteRtInterpreter,
    private val embeddingDim: Int,
) : EmbeddingExtractor {
    private fun prepareYamnetWindow(preprocessedWindow: FloatArray): FloatArray {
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
            imageChannels = channels,
        )
    }

    override fun extractEmbedding(preprocessedWindow: FloatArray): FloatArray {
        val output = FloatArray(embeddingDim)
        interpreter.run(featureBuilder.buildImageTensor(preprocessedWindow), output)
        return l2NormalizeInPlace(output)
    }
}

class CedTinyEmbeddingExtractor(
    private val interpreter: LiteRtInterpreter,
    private val embeddingDim: Int = 192,
    private val featureBuilder: CedTinyFeatureBuilder = CedTinyFeatureBuilder(),
) : EmbeddingExtractor {
    override fun extractEmbedding(preprocessedWindow: FloatArray): FloatArray {
        val output = FloatArray(embeddingDim)
        interpreter.run(featureBuilder.buildMelTensor(preprocessedWindow), output)
        return l2NormalizeInPlace(output)
    }
}

private class ReflectionLiteRtInterpreter(
    modelBytes: ByteArray,
) : LiteRtInterpreter {
    private val interpreterInstance: Any
    private val runMethod: java.lang.reflect.Method
    private val runMultipleMethod: java.lang.reflect.Method
    private val getInputTensorMethod: java.lang.reflect.Method
    private val getOutputTensorMethod: java.lang.reflect.Method
    private val getOutputTensorCountMethod: java.lang.reflect.Method
    private val resizeInputMethod: java.lang.reflect.Method
    private val allocateTensorsMethod: java.lang.reflect.Method
    private val shapeMethod: java.lang.reflect.Method

    private var lastInputSize: Int = -1

    init {
        val interpreterClass = Class.forName("org.tensorflow.lite.Interpreter")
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
        val tensorClass = Class.forName("org.tensorflow.lite.Tensor")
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
        val outputCount = getOutputTensorCountMethod.invoke(interpreterInstance) as Int
        val targetArray = output as? FloatArray

        if (targetArray != null && outputCount > 1) {
            var embeddingIndex = -1
            var embeddingShape: IntArray? = null
            for (index in 0 until outputCount) {
                val tensor = getOutputTensorMethod.invoke(interpreterInstance, index)
                val shape = shapeMethod.invoke(tensor) as IntArray
                if (shape.isNotEmpty() && shape.last() == targetArray.size) {
                    embeddingIndex = index
                    embeddingShape = shape
                    break
                }
            }
            if (embeddingIndex >= 0 && embeddingShape != null) {
                if (embeddingShape.size == 2) {
                    val embFrames = Array(embeddingShape[0]) { FloatArray(embeddingShape[1]) }
                    val outputs = HashMap<Int, Any>(1)
                    outputs[embeddingIndex] = embFrames
                    runMultipleMethod.invoke(interpreterInstance, arrayOf(input), outputs)
                    poolNormalizedFrames(embFrames, targetArray)
                    return
                } else if (embeddingShape.size == 1) {
                    val outputs = HashMap<Int, Any>(1)
                    outputs[embeddingIndex] = targetArray
                    runMultipleMethod.invoke(interpreterInstance, arrayOf(input), outputs)
                    l2NormalizeInPlace(targetArray)
                    return
                }
            }
        }

        val outputTensor = getOutputTensorMethod.invoke(interpreterInstance, 0)
        val outputShape = shapeMethod.invoke(outputTensor) as IntArray

        if (outputShape.size == 2 && targetArray != null) {
            val tempOutput = Array(outputShape[0]) { FloatArray(outputShape[1]) }
            runMethod.invoke(interpreterInstance, input, tempOutput)
            poolNormalizedFrames(tempOutput, targetArray)
        } else {
            runMethod.invoke(interpreterInstance, input, output)
            if (targetArray != null) {
                l2NormalizeInPlace(targetArray)
            }
        }
    }
}

class EmbeddingGemma2AudioExtractor(
    private val encoderInterpreter: SignatureLiteRtInterpreter,
    private val adapterInterpreter: SignatureLiteRtInterpreter,
    private val embeddingDim: Int = 512,
    private val featureBuilder: Gemma4AudioFeatureBuilder = Gemma4AudioFeatureBuilder(),
) : EmbeddingExtractor, AutoCloseable {
    companion object {
        private const val CHUNK_WINDOW = 51
        private const val CHUNK_STRIDE = 48
        private const val CHUNK_OVERLAP = 3
        private const val MEL_BINS = 128
        private const val NUM_LAYERS = 12
        private const val ENCODER_OUTPUT_TOKENS = 12
        private const val ENCODER_OUTPUT_DIM = 1536
        private const val ENCODER_SIGNATURE = "serving_default"
        private const val ADAPTER_SIGNATURE = "audio_adapter_12"
    }

    // Pre-allocated once per extractor instance to avoid ~17k JVM array allocations every 0.5s hop
    private val stateBufferA = allocateStateBuffers()
    private val stateBufferB = allocateStateBuffers()
    private val encFeatures = Array(1) { Array(ENCODER_OUTPUT_TOKENS) { FloatArray(ENCODER_OUTPUT_DIM) } }
    private val encMask = Array(1) { BooleanArray(ENCODER_OUTPUT_TOKENS) }
    private val prevMask = Array(1) { BooleanArray(4) }
    private val segValues = Array(1) { Array(CHUNK_WINDOW) { FloatArray(MEL_BINS) } }
    private val segMask = Array(1) { BooleanArray(CHUNK_WINDOW) }
    private val adapterOutput = Array(1) { Array(ENCODER_OUTPUT_TOKENS) { FloatArray(embeddingDim) } }
    private val encInputs = LinkedHashMap<String, Any>(60)
    private val encOutputs = LinkedHashMap<String, Any>(60)
    private val adapterInputs = mapOf<String, Any>("features" to encFeatures, "mask" to encMask)
    private val adapterOutputs = mapOf<String, Any>("output_0" to adapterOutput)
    private val overlapZeroFrame = FloatArray(MEL_BINS)

    private fun allocateStateBuffers(): MutableMap<String, Any> {
        val state = LinkedHashMap<String, Any>(56)
        for (layer in 0 until NUM_LAYERS) {
            state["conv_padding_$layer"] = Array(1) { Array(4) { FloatArray(1024) } }
            state["prev_k_$layer"] = Array(1) { Array(24) { Array(8) { FloatArray(128) } } }
            state["prev_v_$layer"] = Array(1) { Array(24) { Array(8) { FloatArray(128) } } }
            state["prev_q_$layer"] = Array(1) { Array(12) { Array(8) { FloatArray(128) } } }
        }
        state["feature_state_0"] = FloatArray(3)
        state["feature_state_1"] = FloatArray(3)
        state["prev_features"] = Array(1) { Array(4) { FloatArray(1024) } }
        state["prev_conv_out_mask"] = Array(1) { BooleanArray(24) }
        return state
    }

    private fun zeroStateBuffers(state: Map<String, Any>) {
        for (value in state.values) {
            zeroTensorBuffer(value)
        }
    }

    private fun zeroTensorBuffer(buffer: Any) {
        when (buffer) {
            is FloatArray -> buffer.fill(0f)
            is BooleanArray -> buffer.fill(false)
            is Array<*> -> {
                for (child in buffer) {
                    if (child != null) zeroTensorBuffer(child)
                }
            }
        }
    }

    @Synchronized
    override fun extractEmbedding(preprocessedWindow: FloatArray): FloatArray {
        val raw = featureBuilder.buildFeatures(preprocessedWindow)
        val totalFrames = raw.numFrames + CHUNK_OVERLAP

        zeroStateBuffers(stateBufferA)
        zeroStateBuffers(stateBufferB)
        var inputState = stateBufferA
        var outputState = stateBufferB

        val pooledSum = DoubleArray(embeddingDim)
        var totalValidTokens = 0
        var pos = 0

        while (pos + CHUNK_WINDOW <= totalFrames || pos + CHUNK_OVERLAP < totalFrames) {
            val chunkLen = minOf(CHUNK_WINDOW, totalFrames - pos)
            for (t in 0 until CHUNK_WINDOW) {
                if (t < chunkLen) {
                    val globalIdx = pos + t
                    val srcFrame = if (globalIdx < CHUNK_OVERLAP) overlapZeroFrame else raw.frames[globalIdx - CHUNK_OVERLAP]
                    System.arraycopy(srcFrame, 0, segValues[0][t], 0, MEL_BINS)
                    segMask[0][t] = globalIdx >= CHUNK_OVERLAP && raw.mask[globalIdx - CHUNK_OVERLAP]
                } else {
                    segValues[0][t].fill(0f)
                    segMask[0][t] = false
                }
            }

            encInputs.clear()
            encInputs.putAll(inputState)
            encInputs["segment_values"] = segValues
            encInputs["segment_mask"] = segMask

            encOutputs.clear()
            encOutputs.putAll(outputState)
            encOutputs["features"] = encFeatures
            encOutputs["mask"] = encMask
            encOutputs["prev_mask"] = prevMask

            encoderInterpreter.runSignature(ENCODER_SIGNATURE, encInputs, encOutputs)

            val prevInputState = inputState
            inputState = outputState
            outputState = prevInputState
            zeroStateBuffers(outputState)

            var validTokens = 0
            val outMaskRow = encMask[0]
            for (idx in ENCODER_OUTPUT_TOKENS - 1 downTo 0) {
                if (outMaskRow[idx]) {
                    validTokens = idx + 1
                    break
                }
            }

            if (validTokens > 0) {
                adapterInterpreter.runSignature(ADAPTER_SIGNATURE, adapterInputs, adapterOutputs)
                val tokenRows = adapterOutput[0]
                for (t in 0 until validTokens) {
                    val row = tokenRows[t]
                    for (d in 0 until embeddingDim) {
                        pooledSum[d] += row[d].toDouble()
                    }
                }
                totalValidTokens += validTokens
            }

            pos += CHUNK_STRIDE
        }

        if (totalValidTokens == 0) {
            return FloatArray(embeddingDim)
        }

        val invCount = 1.0 / totalValidTokens.toDouble()
        val pooled = FloatArray(embeddingDim) { d -> (pooledSum[d] * invCount).toFloat() }
        return l2NormalizeInPlace(pooled)
    }

    override fun close() {
        runCatching { encoderInterpreter.close() }
        runCatching { adapterInterpreter.close() }
    }
}

private class ReflectionSignatureLiteRtInterpreter(
    modelFile: File,
    numThreads: Int,
) : SignatureLiteRtInterpreter {
    private val interpreterInstance: Any
    private val runSignatureMethod: java.lang.reflect.Method
    private val closeMethod: java.lang.reflect.Method

    init {
        val interpreterClass = Class.forName("org.tensorflow.lite.Interpreter")
        val optionsClass = Class.forName("org.tensorflow.lite.Interpreter\$Options")
        val optionsInstance = optionsClass.getConstructor().newInstance()
        optionsClass
            .getMethod("setNumThreads", Int::class.javaPrimitiveType)
            .invoke(optionsInstance, numThreads)
        val constructor = interpreterClass.getConstructor(File::class.java, optionsClass)
        interpreterInstance = constructor.newInstance(modelFile, optionsInstance)
        runSignatureMethod = interpreterClass.getMethod(
            "runSignature",
            Map::class.java,
            Map::class.java,
            String::class.java,
        )
        closeMethod = interpreterClass.getMethod("close")
    }

    override fun runSignature(
        signatureName: String,
        inputs: Map<String, Any>,
        outputs: Map<String, Any>,
    ) {
        runSignatureMethod.invoke(interpreterInstance, inputs, outputs, signatureName)
    }

    override fun close() {
        closeMethod.invoke(interpreterInstance)
    }
}
