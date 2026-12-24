package com.focusstack.studio.camera

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

private const val MAX_STACK_EDGE = 2304
private const val MAX_STACK_EDGE_MEDIUM = 2048
private const val MAX_STACK_EDGE_HIGH = 1792
private const val MAX_STACK_EDGE_EXTREME = 1536
private const val ALIGNMENT_EDGE = 384
private const val ALIGNMENT_SEARCH_RADIUS = 10
private const val ALIGNMENT_SAMPLE_STEP = 6
private const val ALIGNMENT_CENTER_CROP = 0.78f
private const val LOCAL_ALIGNMENT_GRID_SPACING = 192
private const val LOCAL_ALIGNMENT_SEARCH_RADIUS = 4
private const val LOCAL_ALIGNMENT_PATCH_RADIUS = 24
private const val LOCAL_ALIGNMENT_SAMPLE_STEP = 4
private const val LOCAL_ALIGNMENT_TEXTURE_FACTOR = 0.65f
private const val LOCAL_ALIGNMENT_MIN_IMPROVEMENT = 0.0015f
private const val LOCAL_ALIGNMENT_MIN_RELATIVE_IMPROVEMENT = 0.06f
private const val LOCAL_ALIGNMENT_TRIGGER_SCALE_DELTA = 0.009f
private const val LOCAL_ALIGNMENT_TRIGGER_MEAN_ABS_DIFF = 0.0115f
private const val LOCAL_ALIGNMENT_MIN_ACCEPTED_NODES = 4
private const val LOCAL_ALIGNMENT_MIN_CONFIDENCE = 0.08f
private const val LOCAL_ALIGNMENT_MAX_ISOLATED_OFFSET = 1.5f
private const val STACK_JPEG_QUALITY = 96
private const val FOCUS_MARGIN_THRESHOLD = 0.12f
private const val LOW_TEXTURE_FACTOR = 0.35f
private const val HIGH_FRAME_FOCUS_MARGIN_THRESHOLD = 0.16f
private const val EXTREME_FRAME_FOCUS_MARGIN_THRESHOLD = 0.19f
private val ALIGNMENT_SCALE_CANDIDATES = floatArrayOf(
    0.965f,
    0.975f,
    0.985f,
    0.995f,
    1.0f,
    1.005f,
    1.015f,
    1.025f,
    1.035f,
)

object NativeFocusStacker {
    fun stackFilesToJpeg(
        frameFiles: List<File>,
        fullResolutionFrameFiles: List<File>? = null,
        onProgress: ((Int) -> Unit)? = null,
        onLog: ((String) -> Unit)? = null,
    ): ByteArray {
        require(frameFiles.isNotEmpty()) {
            "At least one captured frame file is required for Android output."
        }
        val resolvedFullResolutionFiles = when {
            fullResolutionFrameFiles == null -> frameFiles
            fullResolutionFrameFiles.size == frameFiles.size -> fullResolutionFrameFiles
            else -> throw IllegalArgumentException(
                "Full-resolution frame count must match working frame count."
            )
        }

        reportLog(onLog, "stackFilesToJpeg started with ${frameFiles.size} frame file(s)")
        reportProgress(onProgress, 0)

        val referenceIndex = frameFiles.size / 2
        val referenceFrame = loadFrameBufferFromFile(frameFiles[referenceIndex])
        val width = referenceFrame.width
        val height = referenceFrame.height
        reportLog(
            onLog,
            "Loaded reference frame at ${width}x${height} using frame file $referenceIndex",
        )
        reportProgress(onProgress, 6)

        if (frameFiles.size == 1) {
            val jpegBytes = encodeFrameBufferToJpeg(referenceFrame)
            reportProgress(onProgress, 100)
            return jpegBytes
        }

        val alignmentModels = estimateAlignmentModelsFromFiles(
            frameFiles = frameFiles,
            referenceFrame = referenceFrame,
            referenceIndex = referenceIndex,
            onProgress = onProgress,
            onLog = onLog,
        )
        val selection = buildSelectionMapFromFiles(
            frameFiles = frameFiles,
            referenceFrame = referenceFrame,
            referenceIndex = referenceIndex,
            alignmentModels = alignmentModels,
            onProgress = onProgress,
            onLog = onLog,
        )
        reportProgress(onProgress, 68)

        val composedBitmap = composeHighResolutionBitmap(
            frameFiles = resolvedFullResolutionFiles,
            labelMap = selection.labelMap,
            labelWidth = width,
            labelHeight = height,
            referenceIndex = referenceIndex,
            alignmentModels = alignmentModels,
            onProgress = onProgress,
            onLog = onLog,
        )
        val jpegBytes = ByteArrayOutputStream().use { output ->
            composedBitmap.compress(Bitmap.CompressFormat.JPEG, STACK_JPEG_QUALITY, output)
            composedBitmap.recycle()
            output.toByteArray()
        }
        reportLog(onLog, "stackFilesToJpeg finished successfully")
        reportProgress(onProgress, 100)
        return jpegBytes
    }

    fun stackToJpeg(
        frames: List<Bitmap>,
        onProgress: ((Int) -> Unit)? = null,
        onLog: ((String) -> Unit)? = null,
    ): ByteArray {
        require(frames.isNotEmpty()) {
            "At least one captured frame is required for Android output."
        }

        val tempDirectory = createTempDir(prefix = "focus-stack-native-")
        return try {
            val workingMaxEdge = resolveMaxStackEdge(frames.size)
            val targetDimensions = resolveTargetDimensions(frames.first(), workingMaxEdge)
            val workingFiles = frames.mapIndexed { index, frame ->
                val normalizedFrame = normalizeFrame(
                    frame = frame,
                    targetWidth = targetDimensions.first,
                    targetHeight = targetDimensions.second,
                )
                try {
                    val outputFile = File(
                        tempDirectory,
                        "stack_input_${(index + 1).toString().padStart(2, '0')}.jpg",
                    )
                    saveBitmapJpeg(normalizedFrame, outputFile, STACK_JPEG_QUALITY)
                    outputFile
                } finally {
                    if (normalizedFrame !== frame && !normalizedFrame.isRecycled) {
                        normalizedFrame.recycle()
                    }
                }
            }
            val fullResolutionFiles = frames.mapIndexed { index, frame ->
                val normalizedFrame = ensureArgb8888(frame)
                try {
                    val outputFile = File(
                        tempDirectory,
                        "full_input_${(index + 1).toString().padStart(2, '0')}.jpg",
                    )
                    saveBitmapJpeg(normalizedFrame, outputFile, STACK_JPEG_QUALITY)
                    outputFile
                } finally {
                    if (normalizedFrame !== frame && !normalizedFrame.isRecycled) {
                        normalizedFrame.recycle()
                    }
                }
            }
            stackFilesToJpeg(
                frameFiles = workingFiles,
                fullResolutionFrameFiles = fullResolutionFiles,
                onProgress = onProgress,
                onLog = onLog,
            )
        } finally {
            tempDirectory.deleteRecursively()
        }
    }

    private fun estimateAlignmentModelsFromFiles(
        frameFiles: List<File>,
        referenceFrame: FrameBuffer,
        referenceIndex: Int,
        onProgress: ((Int) -> Unit)?,
        onLog: ((String) -> Unit)?,
    ): List<AlignmentModel> {
        val alignmentModels = MutableList(frameFiles.size) {
            AlignmentModel(globalTransform = AlignmentTransform(0, 0, 1f))
        }
        val referencePreview = downsampleGray(
            gray = referenceFrame.gray,
            width = referenceFrame.width,
            height = referenceFrame.height,
            maxEdge = ALIGNMENT_EDGE,
        )
        val referenceTexture = focusMeasure(
            gray = referenceFrame.gray,
            width = referenceFrame.width,
            height = referenceFrame.height,
        )
        var averageReferenceTexture = 0.0
        referenceTexture.forEach { score ->
            averageReferenceTexture += score.toDouble()
        }
        averageReferenceTexture /= max(1, referenceTexture.size)
        reportLog(
            onLog,
            "Using frame file $referenceIndex as scale-aware reference at preview size ${referencePreview.width}x${referencePreview.height}",
        )
        reportProgress(onProgress, 10)

        val totalCandidates = max(1, frameFiles.size - 1)
        var completedCandidates = 0
        for (frameIndex in frameFiles.indices) {
            if (frameIndex == referenceIndex) {
                continue
            }
            val candidateFrame = loadFrameBufferFromFile(
                file = frameFiles[frameIndex],
                targetWidth = referenceFrame.width,
                targetHeight = referenceFrame.height,
            )
            val candidatePreview = downsampleGray(
                gray = candidateFrame.gray,
                width = candidateFrame.width,
                height = candidateFrame.height,
                maxEdge = ALIGNMENT_EDGE,
            )
            val estimate = estimateScaleAndTranslation(referencePreview, candidatePreview)
            val localField = estimateLocalAlignmentField(
                referenceFrame = referenceFrame,
                candidateFrame = candidateFrame,
                globalTransform = estimate.transform,
                globalMeanAbsDiff = estimate.meanAbsDiff,
                referenceTexture = referenceTexture,
                averageReferenceTexture = averageReferenceTexture.toFloat(),
            )
            alignmentModels[frameIndex] = AlignmentModel(
                globalTransform = estimate.transform,
                localField = localField,
            )
            reportLog(
                onLog,
                buildString {
                    append(
                        "Alignment frame $frameIndex transform dx=${estimate.transform.dx} dy=${estimate.transform.dy} scale=${formatScale(estimate.transform.scale)} meanAbsDiff=${formatScore(estimate.meanAbsDiff)}"
                    )
                    if (localField != null) {
                        append(
                            " localNodes=${localField.acceptedNodeCount} localImprovement=${formatScore(localField.averageImprovement)}"
                        )
                    }
                },
            )
            completedCandidates += 1
            reportProgress(onProgress, 10 + (completedCandidates * 18 / totalCandidates))
        }
        return alignmentModels
    }

    private fun buildSelectionMapFromFiles(
        frameFiles: List<File>,
        referenceFrame: FrameBuffer,
        referenceIndex: Int,
        alignmentModels: List<AlignmentModel>,
        onProgress: ((Int) -> Unit)?,
        onLog: ((String) -> Unit)?,
    ): SelectionResult {
        val width = referenceFrame.width
        val height = referenceFrame.height
        val pixelCount = width * height
        val bestMap = IntArray(pixelCount) { referenceIndex }
        val bestScores = FloatArray(pixelCount)
        val secondScores = FloatArray(pixelCount)
        val referenceFocusMap = focusMeasure(referenceFrame.gray, width, height)
        System.arraycopy(referenceFocusMap, 0, bestScores, 0, pixelCount)
        reportProgress(onProgress, 30)

        val totalCandidates = max(1, frameFiles.size - 1)
        var completedCandidates = 0
        for (frameIndex in frameFiles.indices) {
            if (frameIndex == referenceIndex) {
                continue
            }

            val candidateFrame = loadFrameBufferFromFile(
                file = frameFiles[frameIndex],
                targetWidth = width,
                targetHeight = height,
            )
            val alignedFrame = applyAlignmentModel(candidateFrame, alignmentModels[frameIndex])
            val focusMap = focusMeasure(alignedFrame.gray, width, height)
            for (pixelIndex in 0 until pixelCount) {
                val score = focusMap[pixelIndex]
                if (score >= bestScores[pixelIndex]) {
                    secondScores[pixelIndex] = bestScores[pixelIndex]
                    bestScores[pixelIndex] = score
                    bestMap[pixelIndex] = frameIndex
                } else if (score > secondScores[pixelIndex]) {
                    secondScores[pixelIndex] = score
                }
            }
            completedCandidates += 1
            reportProgress(onProgress, 30 + (completedCandidates * 28 / totalCandidates))
        }

        val stabilizedBestMap = stabilizeSelectionMap(
            rawBestMap = bestMap,
            bestScores = bestScores,
            secondScores = secondScores,
            referenceIndex = referenceIndex,
            width = width,
            height = height,
            frameCount = frameFiles.size,
            onLog = onLog,
        )
        val sourceCounts = IntArray(frameFiles.size)
        stabilizedBestMap.forEach { frameIndex: Int ->
            if (frameIndex in sourceCounts.indices) {
                sourceCounts[frameIndex] += 1
            }
        }
        reportLog(
            onLog,
            "Best-map distribution: ${
                sourceCounts.mapIndexed { index, count ->
                    "f$index=${formatPercent(count.toFloat() / pixelCount.toFloat())}"
                }.joinToString(", ")
            }",
        )
        return SelectionResult(stabilizedBestMap)
    }

    private fun composeHighResolutionBitmap(
        frameFiles: List<File>,
        labelMap: IntArray,
        labelWidth: Int,
        labelHeight: Int,
        referenceIndex: Int,
        alignmentModels: List<AlignmentModel>,
        onProgress: ((Int) -> Unit)?,
        onLog: ((String) -> Unit)?,
    ): Bitmap {
        val referenceFrame = loadColorFrameFromFile(frameFiles[referenceIndex])
        val outputWidth = referenceFrame.width
        val outputHeight = referenceFrame.height
        val outputPixels = referenceFrame.pixels.copyOf()
        val labelAssignments = buildLabelAssignments(labelMap, frameFiles.size)
        val usedFrameCount = labelAssignments.countIndexed { index, assignments ->
            index != referenceIndex && assignments.isNotEmpty()
        }
        reportLog(
            onLog,
            "Composing high-resolution result at ${outputWidth}x${outputHeight} using ${usedFrameCount + 1} source frame(s)",
        )

        val scaleX = outputWidth.toFloat() / labelWidth.toFloat()
        val scaleY = outputHeight.toFloat() / labelHeight.toFloat()
        var composedFrames = 0
        for (frameIndex in frameFiles.indices) {
            if (frameIndex == referenceIndex) {
                continue
            }
            val assignments = labelAssignments[frameIndex]
            if (assignments.isEmpty()) {
                continue
            }

            val frame = loadColorFrameFromFile(
                file = frameFiles[frameIndex],
                targetWidth = outputWidth,
                targetHeight = outputHeight,
            )
            val scaledAlignmentModel = alignmentModels[frameIndex].scaled(
                scaleX = scaleX,
                scaleY = scaleY,
                targetWidth = outputWidth,
                targetHeight = outputHeight,
            )
            composeAssignedBlocks(
                outputPixels = outputPixels,
                outputWidth = outputWidth,
                outputHeight = outputHeight,
                sourceFrame = frame,
                assignedLabels = assignments,
                labelWidth = labelWidth,
                labelHeight = labelHeight,
                alignmentModel = scaledAlignmentModel,
            )
            composedFrames += 1
            reportProgress(onProgress, 72 + (composedFrames * 22 / max(1, usedFrameCount)))
        }

        val sharpenedPixels = unsharpMask(outputPixels, outputWidth, outputHeight)
        reportProgress(onProgress, 97)
        return Bitmap.createBitmap(outputWidth, outputHeight, Bitmap.Config.ARGB_8888).apply {
            setPixels(sharpenedPixels, 0, outputWidth, 0, 0, outputWidth, outputHeight)
        }
    }

    private fun buildLabelAssignments(
        labelMap: IntArray,
        frameCount: Int,
    ): Array<IntArray> {
        val counts = IntArray(frameCount)
        labelMap.forEach { frameIndex ->
            if (frameIndex in 0 until frameCount) {
                counts[frameIndex] += 1
            }
        }
        val assignments = Array(frameCount) { frameIndex ->
            IntArray(counts[frameIndex])
        }
        val offsets = IntArray(frameCount)
        labelMap.forEachIndexed { labelIndex, frameIndex ->
            if (frameIndex !in 0 until frameCount) {
                return@forEachIndexed
            }
            assignments[frameIndex][offsets[frameIndex]] = labelIndex
            offsets[frameIndex] += 1
        }
        return assignments
    }

    private fun composeAssignedBlocks(
        outputPixels: IntArray,
        outputWidth: Int,
        outputHeight: Int,
        sourceFrame: ColorFrameBuffer,
        assignedLabels: IntArray,
        labelWidth: Int,
        labelHeight: Int,
        alignmentModel: AlignmentModel,
    ) {
        for (labelIndex in assignedLabels) {
            val labelX = labelIndex % labelWidth
            val labelY = labelIndex / labelWidth
            val blockStartX = (labelX * outputWidth) / labelWidth
            val blockStartY = (labelY * outputHeight) / labelHeight
            val blockEndX = max(blockStartX + 1, ((labelX + 1) * outputWidth) / labelWidth).coerceAtMost(outputWidth)
            val blockEndY = max(blockStartY + 1, ((labelY + 1) * outputHeight) / labelHeight).coerceAtMost(outputHeight)
            for (y in blockStartY until blockEndY) {
                val targetRow = y * outputWidth
                val targetY = y.toFloat()
                for (x in blockStartX until blockEndX) {
                    val coordinate = buildSourceCoordinate(
                        targetX = x.toFloat(),
                        targetY = targetY,
                        sourceWidth = sourceFrame.width,
                        sourceHeight = sourceFrame.height,
                        globalTransform = alignmentModel.globalTransform,
                        localField = alignmentModel.localField,
                    )
                    val sampleY = coordinate.y.roundToInt().coerceIn(0, sourceFrame.height - 1)
                    val sourceRow = sampleY * sourceFrame.width
                    val sampleX = coordinate.x.roundToInt().coerceIn(0, sourceFrame.width - 1)
                    outputPixels[targetRow + x] = sourceFrame.pixels[sourceRow + sampleX]
                }
            }
        }
    }

    private fun estimateScaleAndTranslation(
        reference: GrayImage,
        candidate: GrayImage,
    ): AlignmentEstimate {
        val width = min(reference.width, candidate.width)
        val height = min(reference.height, candidate.height)
        val cropStartX = ((width * (1f - ALIGNMENT_CENTER_CROP)) * 0.5f).roundToInt().coerceAtLeast(2)
        val cropEndX = (width - cropStartX).coerceAtMost(width - 2)
        val cropStartY = ((height * (1f - ALIGNMENT_CENTER_CROP)) * 0.5f).roundToInt().coerceAtLeast(2)
        val cropEndY = (height - cropStartY).coerceAtMost(height - 2)
        val centerX = (width - 1) * 0.5f
        val centerY = (height - 1) * 0.5f
        var bestScore = Float.POSITIVE_INFINITY
        var bestDx = 0
        var bestDy = 0
        var bestScale = 1f

        for (scale in ALIGNMENT_SCALE_CANDIDATES) {
            for (dy in -ALIGNMENT_SEARCH_RADIUS..ALIGNMENT_SEARCH_RADIUS) {
                for (dx in -ALIGNMENT_SEARCH_RADIUS..ALIGNMENT_SEARCH_RADIUS) {
                    var score = 0f
                    var samples = 0
                    for (y in cropStartY until cropEndY step ALIGNMENT_SAMPLE_STEP) {
                        val referenceRow = y * reference.width
                        for (x in cropStartX until cropEndX step ALIGNMENT_SAMPLE_STEP) {
                            val sourceX = centerX + ((x.toFloat() - centerX - dx) / scale)
                            val sourceY = centerY + ((y.toFloat() - centerY - dy) / scale)
                            if (
                                sourceX < 1f ||
                                sourceX > candidate.width - 2f ||
                                sourceY < 1f ||
                                sourceY > candidate.height - 2f
                            ) {
                                continue
                            }
                            val candidateValue = sampleGrayBilinear(candidate, sourceX, sourceY)
                            score += abs(reference.values[referenceRow + x] - candidateValue)
                            samples += 1
                        }
                    }
                    if (samples == 0) {
                        continue
                    }
                    val averageScore = score / samples.toFloat()
                    if (averageScore < bestScore) {
                        bestScore = averageScore
                        bestDx = dx
                        bestDy = dy
                        bestScale = scale
                    }
                }
            }
        }

        return AlignmentEstimate(
            transform = AlignmentTransform(
                dx = (bestDx * reference.scaleX).roundToInt(),
                dy = (bestDy * reference.scaleY).roundToInt(),
                scale = bestScale,
            ),
            meanAbsDiff = bestScore,
        )
    }

    private fun estimateLocalAlignmentField(
        referenceFrame: FrameBuffer,
        candidateFrame: FrameBuffer,
        globalTransform: AlignmentTransform,
        globalMeanAbsDiff: Float,
        referenceTexture: FloatArray,
        averageReferenceTexture: Float,
    ): LocalAlignmentField? {
        if (!shouldEstimateLocalAlignmentField(globalTransform, globalMeanAbsDiff)) {
            return null
        }

        val width = referenceFrame.width
        val height = referenceFrame.height
        val gridWidth = resolveLocalAlignmentGridDimension(width)
        val gridHeight = resolveLocalAlignmentGridDimension(height)
        val gridSize = gridWidth * gridHeight
        val offsetDx = FloatArray(gridSize)
        val offsetDy = FloatArray(gridSize)
        val confidence = FloatArray(gridSize)
        val improvements = FloatArray(gridSize)
        val candidateImage = GrayImage(
            width = candidateFrame.width,
            height = candidateFrame.height,
            values = candidateFrame.gray,
            scaleX = 1f,
            scaleY = 1f,
        )
        val textureThreshold = averageReferenceTexture * LOCAL_ALIGNMENT_TEXTURE_FACTOR
        var acceptedNodes = 0
        var totalImprovement = 0f

        for (gridY in 0 until gridHeight) {
            val targetY = buildGridPosition(gridY, gridHeight, height)
            for (gridX in 0 until gridWidth) {
                val targetX = buildGridPosition(gridX, gridWidth, width)
                val nodeIndex = gridY * gridWidth + gridX
                val textureScore = computePatchTextureScore(
                    textureMap = referenceTexture,
                    width = width,
                    height = height,
                    centerX = targetX,
                    centerY = targetY,
                )
                if (textureScore < textureThreshold) {
                    continue
                }

                val baselineScore = computePatchMatchScore(
                    referenceGray = referenceFrame.gray,
                    width = width,
                    height = height,
                    candidateImage = candidateImage,
                    globalTransform = globalTransform,
                    centerX = targetX,
                    centerY = targetY,
                    localDx = 0f,
                    localDy = 0f,
                )
                if (!baselineScore.isFinite()) {
                    continue
                }

                var bestDx = 0f
                var bestDy = 0f
                var bestScore = baselineScore
                for (searchDy in -LOCAL_ALIGNMENT_SEARCH_RADIUS..LOCAL_ALIGNMENT_SEARCH_RADIUS) {
                    for (searchDx in -LOCAL_ALIGNMENT_SEARCH_RADIUS..LOCAL_ALIGNMENT_SEARCH_RADIUS) {
                        if (searchDx == 0 && searchDy == 0) {
                            continue
                        }
                        val candidateScore = computePatchMatchScore(
                            referenceGray = referenceFrame.gray,
                            width = width,
                            height = height,
                            candidateImage = candidateImage,
                            globalTransform = globalTransform,
                            centerX = targetX,
                            centerY = targetY,
                            localDx = searchDx.toFloat(),
                            localDy = searchDy.toFloat(),
                        )
                        if (candidateScore < bestScore) {
                            bestScore = candidateScore
                            bestDx = searchDx.toFloat()
                            bestDy = searchDy.toFloat()
                        }
                    }
                }

                val minimumImprovement = max(
                    LOCAL_ALIGNMENT_MIN_IMPROVEMENT,
                    baselineScore * LOCAL_ALIGNMENT_MIN_RELATIVE_IMPROVEMENT,
                )
                val improvement = baselineScore - bestScore
                if (improvement < minimumImprovement || (bestDx == 0f && bestDy == 0f)) {
                    continue
                }

                offsetDx[nodeIndex] = bestDx
                offsetDy[nodeIndex] = bestDy
                confidence[nodeIndex] = (improvement / max(0.0001f, baselineScore)).coerceIn(0f, 1f)
                improvements[nodeIndex] = improvement
                acceptedNodes += 1
                totalImprovement += improvement
            }
        }

        if (acceptedNodes < LOCAL_ALIGNMENT_MIN_ACCEPTED_NODES) {
            return null
        }

        val smoothedField = smoothLocalAlignmentField(
            imageWidth = width,
            imageHeight = height,
            gridWidth = gridWidth,
            gridHeight = gridHeight,
            offsetDx = offsetDx,
            offsetDy = offsetDy,
            confidence = confidence,
            improvements = improvements,
        )
        return if (smoothedField.acceptedNodeCount >= LOCAL_ALIGNMENT_MIN_ACCEPTED_NODES) {
            smoothedField
        } else {
            null
        }
    }

    private fun shouldEstimateLocalAlignmentField(
        globalTransform: AlignmentTransform,
        globalMeanAbsDiff: Float,
    ): Boolean {
        return abs(globalTransform.scale - 1f) >= LOCAL_ALIGNMENT_TRIGGER_SCALE_DELTA ||
            abs(globalTransform.dx) >= 2 ||
            abs(globalTransform.dy) >= 2 ||
            globalMeanAbsDiff >= LOCAL_ALIGNMENT_TRIGGER_MEAN_ABS_DIFF
    }

    private fun resolveLocalAlignmentGridDimension(imageExtent: Int): Int {
        return max(4, ((imageExtent + LOCAL_ALIGNMENT_GRID_SPACING - 1) / LOCAL_ALIGNMENT_GRID_SPACING) + 1)
    }

    private fun buildGridPosition(
        gridIndex: Int,
        gridExtent: Int,
        imageExtent: Int,
    ): Float {
        if (gridExtent <= 1 || imageExtent <= 1) {
            return (imageExtent - 1).coerceAtLeast(0) * 0.5f
        }
        return gridIndex.toFloat() * (imageExtent - 1).toFloat() / (gridExtent - 1).toFloat()
    }

    private fun computePatchTextureScore(
        textureMap: FloatArray,
        width: Int,
        height: Int,
        centerX: Float,
        centerY: Float,
    ): Float {
        val startX = max(1, centerX.roundToInt() - LOCAL_ALIGNMENT_PATCH_RADIUS)
        val endX = min(width - 2, centerX.roundToInt() + LOCAL_ALIGNMENT_PATCH_RADIUS)
        val startY = max(1, centerY.roundToInt() - LOCAL_ALIGNMENT_PATCH_RADIUS)
        val endY = min(height - 2, centerY.roundToInt() + LOCAL_ALIGNMENT_PATCH_RADIUS)
        var accumulatedTexture = 0f
        var samples = 0
        for (y in startY..endY step LOCAL_ALIGNMENT_SAMPLE_STEP) {
            val rowOffset = y * width
            for (x in startX..endX step LOCAL_ALIGNMENT_SAMPLE_STEP) {
                accumulatedTexture += textureMap[rowOffset + x]
                samples += 1
            }
        }
        if (samples == 0) {
            return 0f
        }
        return accumulatedTexture / samples.toFloat()
    }

    private fun computePatchMatchScore(
        referenceGray: FloatArray,
        width: Int,
        height: Int,
        candidateImage: GrayImage,
        globalTransform: AlignmentTransform,
        centerX: Float,
        centerY: Float,
        localDx: Float,
        localDy: Float,
    ): Float {
        val startX = max(1, centerX.roundToInt() - LOCAL_ALIGNMENT_PATCH_RADIUS)
        val endX = min(width - 2, centerX.roundToInt() + LOCAL_ALIGNMENT_PATCH_RADIUS)
        val startY = max(1, centerY.roundToInt() - LOCAL_ALIGNMENT_PATCH_RADIUS)
        val endY = min(height - 2, centerY.roundToInt() + LOCAL_ALIGNMENT_PATCH_RADIUS)
        var score = 0f
        var samples = 0
        for (y in startY..endY step LOCAL_ALIGNMENT_SAMPLE_STEP) {
            val referenceRow = y * width
            for (x in startX..endX step LOCAL_ALIGNMENT_SAMPLE_STEP) {
                val coordinate = buildSourceCoordinate(
                    targetX = x.toFloat(),
                    targetY = y.toFloat(),
                    sourceWidth = candidateImage.width,
                    sourceHeight = candidateImage.height,
                    globalTransform = globalTransform,
                    localDx = localDx,
                    localDy = localDy,
                )
                if (
                    coordinate.x < 1f ||
                    coordinate.x > candidateImage.width - 2f ||
                    coordinate.y < 1f ||
                    coordinate.y > candidateImage.height - 2f
                ) {
                    continue
                }
                val candidateValue = sampleGrayBilinear(candidateImage, coordinate.x, coordinate.y)
                score += abs(referenceGray[referenceRow + x] - candidateValue)
                samples += 1
            }
        }
        if (samples == 0) {
            return Float.POSITIVE_INFINITY
        }
        return score / samples.toFloat()
    }

    private fun smoothLocalAlignmentField(
        imageWidth: Int,
        imageHeight: Int,
        gridWidth: Int,
        gridHeight: Int,
        offsetDx: FloatArray,
        offsetDy: FloatArray,
        confidence: FloatArray,
        improvements: FloatArray,
    ): LocalAlignmentField {
        val smoothedDx = FloatArray(offsetDx.size)
        val smoothedDy = FloatArray(offsetDy.size)
        val smoothedConfidence = FloatArray(confidence.size)
        var acceptedNodes = 0
        var totalImprovement = 0f

        for (gridY in 0 until gridHeight) {
            for (gridX in 0 until gridWidth) {
                val nodeIndex = gridY * gridWidth + gridX
                val nodeConfidence = confidence[nodeIndex]
                if (nodeConfidence < LOCAL_ALIGNMENT_MIN_CONFIDENCE) {
                    continue
                }

                val confidentNeighbors = countConfidentNeighbors(
                    confidence = confidence,
                    gridWidth = gridWidth,
                    gridHeight = gridHeight,
                    centerX = gridX,
                    centerY = gridY,
                )
                val maxOffset = max(abs(offsetDx[nodeIndex]), abs(offsetDy[nodeIndex]))
                if (confidentNeighbors < 2 && maxOffset > LOCAL_ALIGNMENT_MAX_ISOLATED_OFFSET) {
                    continue
                }

                var weightedDx = 0f
                var weightedDy = 0f
                var totalWeight = 0f
                for (neighborY in max(0, gridY - 1)..min(gridHeight - 1, gridY + 1)) {
                    for (neighborX in max(0, gridX - 1)..min(gridWidth - 1, gridX + 1)) {
                        val neighborIndex = neighborY * gridWidth + neighborX
                        val neighborConfidence = confidence[neighborIndex]
                        if (neighborConfidence <= 0f) {
                            continue
                        }
                        val weight = if (neighborIndex == nodeIndex) {
                            neighborConfidence * 1.5f
                        } else {
                            neighborConfidence
                        }
                        weightedDx += offsetDx[neighborIndex] * weight
                        weightedDy += offsetDy[neighborIndex] * weight
                        totalWeight += weight
                    }
                }
                if (totalWeight <= 0.0001f) {
                    continue
                }

                smoothedDx[nodeIndex] = weightedDx / totalWeight
                smoothedDy[nodeIndex] = weightedDy / totalWeight
                smoothedConfidence[nodeIndex] = nodeConfidence
                acceptedNodes += 1
                totalImprovement += improvements[nodeIndex]
            }
        }

        return LocalAlignmentField(
            imageWidth = imageWidth,
            imageHeight = imageHeight,
            gridWidth = gridWidth,
            gridHeight = gridHeight,
            offsetDx = smoothedDx,
            offsetDy = smoothedDy,
            confidence = smoothedConfidence,
            acceptedNodeCount = acceptedNodes,
            averageImprovement = if (acceptedNodes <= 0) 0f else totalImprovement / acceptedNodes.toFloat(),
        )
    }

    private fun countConfidentNeighbors(
        confidence: FloatArray,
        gridWidth: Int,
        gridHeight: Int,
        centerX: Int,
        centerY: Int,
    ): Int {
        var count = 0
        for (neighborY in max(0, centerY - 1)..min(gridHeight - 1, centerY + 1)) {
            for (neighborX in max(0, centerX - 1)..min(gridWidth - 1, centerX + 1)) {
                val neighborIndex = neighborY * gridWidth + neighborX
                if (confidence[neighborIndex] >= LOCAL_ALIGNMENT_MIN_CONFIDENCE) {
                    count += 1
                }
            }
        }
        return count
    }

    private fun stabilizeSelectionMap(
        rawBestMap: IntArray,
        bestScores: FloatArray,
        secondScores: FloatArray,
        referenceIndex: Int,
        width: Int,
        height: Int,
        frameCount: Int,
        onLog: ((String) -> Unit)?,
    ): IntArray {
        var averageScore = 0.0
        bestScores.forEach { score ->
            averageScore += score.toDouble()
        }
        averageScore /= max(1, bestScores.size)
        val lowTextureThreshold = (averageScore * LOW_TEXTURE_FACTOR).toFloat()
        val focusMarginThreshold = resolveFocusMarginThreshold(frameCount)
        val filteredMap = IntArray(rawBestMap.size)
        var uncertainCount = 0
        for (index in rawBestMap.indices) {
            val bestScore = bestScores[index]
            val secondScore = secondScores[index]
            val relativeMargin = if (bestScore <= 0.0001f) {
                0f
            } else {
                (bestScore - secondScore) / bestScore
            }
            val isLowTexture = bestScore < lowTextureThreshold
            val isUncertain = relativeMargin < focusMarginThreshold
            filteredMap[index] = if (isLowTexture || isUncertain) {
                referenceIndex
            } else {
                rawBestMap[index]
            }
            if (isLowTexture || isUncertain) {
                uncertainCount += 1
            }
        }
        reportLog(
            onLog,
            "Selection filtering kept ${
                formatPercent(1f - uncertainCount.toFloat() / rawBestMap.size.toFloat())
            } confident pixels with lowTextureThreshold=${formatScore(lowTextureThreshold)} marginThreshold=${formatScore(focusMarginThreshold)}",
        )
        val firstPass = majorityFilter(
            labels = filteredMap,
            width = width,
            height = height,
            frameCount = frameCount,
            radius = 1,
        )
        val secondPass = majorityFilter(
            labels = firstPass,
            width = width,
            height = height,
            frameCount = frameCount,
            radius = if (frameCount >= 32) 2 else 1,
        )
        val minimumComponentSize = resolveMinimumComponentSize(width, height, frameCount)
        val cleanedMap = suppressTinyComponents(
            labels = secondPass,
            width = width,
            height = height,
            frameCount = frameCount,
            referenceIndex = referenceIndex,
            minimumComponentSize = minimumComponentSize,
            onLog = onLog,
        )
        val coverageSuppressedMap = suppressSparseFrameAssignments(
            labels = cleanedMap,
            frameCount = frameCount,
            referenceIndex = referenceIndex,
            minimumCoveragePixels = resolveMinimumFrameCoveragePixels(
                pixelCount = width * height,
                frameCount = frameCount,
                minimumComponentSize = minimumComponentSize,
            ),
            onLog = onLog,
        )
        return majorityFilter(
            labels = coverageSuppressedMap,
            width = width,
            height = height,
            frameCount = frameCount,
            radius = 1,
        )
    }

    private fun majorityFilter(
        labels: IntArray,
        width: Int,
        height: Int,
        frameCount: Int,
        radius: Int,
    ): IntArray {
        if (radius <= 0) {
            return labels.copyOf()
        }

        val filtered = IntArray(labels.size)
        val counts = IntArray(frameCount)
        val touchedLabels = IntArray((radius * 2 + 1) * (radius * 2 + 1))
        for (y in 0 until height) {
            for (x in 0 until width) {
                var touchedCount = 0
                var bestLabel = labels[y * width + x]
                var bestCount = -1
                for (dy in -radius..radius) {
                    val sampleY = reflectIndex(y + dy, height)
                    val rowOffset = sampleY * width
                    for (dx in -radius..radius) {
                        val sampleX = reflectIndex(x + dx, width)
                        val label = labels[rowOffset + sampleX].coerceIn(0, frameCount - 1)
                        if (counts[label] == 0) {
                            touchedLabels[touchedCount] = label
                            touchedCount += 1
                        }
                        counts[label] += 1
                        if (counts[label] > bestCount) {
                            bestCount = counts[label]
                            bestLabel = label
                        }
                    }
                }
                for (touchedIndex in 0 until touchedCount) {
                    counts[touchedLabels[touchedIndex]] = 0
                }
                filtered[y * width + x] = bestLabel
            }
        }
        return filtered
    }

    private fun resolveFocusMarginThreshold(frameCount: Int): Float {
        return when {
            frameCount >= 48 -> EXTREME_FRAME_FOCUS_MARGIN_THRESHOLD
            frameCount >= 28 -> HIGH_FRAME_FOCUS_MARGIN_THRESHOLD
            else -> FOCUS_MARGIN_THRESHOLD
        }
    }

    private fun resolveMinimumComponentSize(
        width: Int,
        height: Int,
        frameCount: Int,
    ): Int {
        val pixelCount = max(1, width * height)
        val adaptiveBase = max(18, pixelCount / 65_000)
        return when {
            frameCount >= 48 -> max(adaptiveBase, 72)
            frameCount >= 32 -> max(adaptiveBase, 56)
            frameCount >= 20 -> max(adaptiveBase, 42)
            frameCount >= 12 -> max(adaptiveBase, 30)
            else -> adaptiveBase
        }
    }

    private fun resolveMinimumFrameCoveragePixels(
        pixelCount: Int,
        frameCount: Int,
        minimumComponentSize: Int,
    ): Int {
        val adaptiveCoverage = max(minimumComponentSize * 6, pixelCount / 900)
        return when {
            frameCount >= 48 -> max(adaptiveCoverage, 2600)
            frameCount >= 32 -> max(adaptiveCoverage, 1800)
            frameCount >= 20 -> max(adaptiveCoverage, 1200)
            else -> adaptiveCoverage
        }
    }

    private fun suppressTinyComponents(
        labels: IntArray,
        width: Int,
        height: Int,
        frameCount: Int,
        referenceIndex: Int,
        minimumComponentSize: Int,
        onLog: ((String) -> Unit)?,
    ): IntArray {
        if (labels.isEmpty() || minimumComponentSize <= 1) {
            return labels.copyOf()
        }

        val cleaned = labels.copyOf()
        val visited = BooleanArray(cleaned.size)
        val queue = IntArray(cleaned.size)
        val neighborCounts = IntArray(frameCount)
        val touchedNeighbors = IntArray(frameCount)
        var removedComponents = 0
        var removedPixels = 0

        for (startIndex in cleaned.indices) {
            if (visited[startIndex]) {
                continue
            }

            val label = cleaned[startIndex].coerceIn(0, frameCount - 1)
            var queueHead = 0
            var queueTail = 0
            var touchedNeighborCount = 0
            visited[startIndex] = true
            queue[queueTail++] = startIndex

            while (queueHead < queueTail) {
                val pixelIndex = queue[queueHead++]
                val x = pixelIndex % width
                val y = pixelIndex / width

                fun visitNeighbor(neighborIndex: Int) {
                    val neighborLabel = cleaned[neighborIndex].coerceIn(0, frameCount - 1)
                    if (neighborLabel == label) {
                        if (!visited[neighborIndex]) {
                            visited[neighborIndex] = true
                            queue[queueTail++] = neighborIndex
                        }
                        return
                    }
                    if (neighborCounts[neighborLabel] == 0) {
                        touchedNeighbors[touchedNeighborCount++] = neighborLabel
                    }
                    neighborCounts[neighborLabel] += 1
                }

                if (x > 0) {
                    visitNeighbor(pixelIndex - 1)
                }
                if (x + 1 < width) {
                    visitNeighbor(pixelIndex + 1)
                }
                if (y > 0) {
                    visitNeighbor(pixelIndex - width)
                }
                if (y + 1 < height) {
                    visitNeighbor(pixelIndex + width)
                }
            }

            val componentSize = queueTail
            val replacementLabel = resolveReplacementLabel(
                touchedNeighbors = touchedNeighbors,
                neighborCounts = neighborCounts,
                touchedNeighborCount = touchedNeighborCount,
                fallbackLabel = referenceIndex,
            )
            for (touchedIndex in 0 until touchedNeighborCount) {
                neighborCounts[touchedNeighbors[touchedIndex]] = 0
            }

            if (label == referenceIndex || componentSize >= minimumComponentSize || replacementLabel == label) {
                continue
            }

            for (componentIndex in 0 until queueTail) {
                cleaned[queue[componentIndex]] = replacementLabel
            }
            removedComponents += 1
            removedPixels += componentSize
        }

        reportLog(
            onLog,
            "Suppressed $removedComponents tiny component(s) covering ${
                formatPercent(removedPixels.toFloat() / max(1, cleaned.size).toFloat())
            } using minimumComponentSize=$minimumComponentSize",
        )
        return cleaned
    }

    private fun suppressSparseFrameAssignments(
        labels: IntArray,
        frameCount: Int,
        referenceIndex: Int,
        minimumCoveragePixels: Int,
        onLog: ((String) -> Unit)?,
    ): IntArray {
        if (labels.isEmpty() || minimumCoveragePixels <= 0) {
            return labels.copyOf()
        }

        val counts = IntArray(frameCount)
        labels.forEach { label ->
            val clampedLabel = label.coerceIn(0, frameCount - 1)
            counts[clampedLabel] += 1
        }
        val suppressedLabels = BooleanArray(frameCount)
        var suppressedFrameCount = 0
        for (frameIndex in 0 until frameCount) {
            if (frameIndex == referenceIndex) {
                continue
            }
            if (counts[frameIndex] in 1 until minimumCoveragePixels) {
                suppressedLabels[frameIndex] = true
                suppressedFrameCount += 1
            }
        }
        if (suppressedFrameCount == 0) {
            reportLog(
                onLog,
                "Sparse frame suppression skipped with minimumCoveragePixels=$minimumCoveragePixels",
            )
            return labels.copyOf()
        }

        val suppressed = labels.copyOf()
        var reassignedPixels = 0
        for (index in suppressed.indices) {
            val label = suppressed[index].coerceIn(0, frameCount - 1)
            if (suppressedLabels[label]) {
                suppressed[index] = referenceIndex
                reassignedPixels += 1
            }
        }
        reportLog(
            onLog,
            "Suppressed $suppressedFrameCount sparse source frame(s) covering ${
                formatPercent(reassignedPixels.toFloat() / max(1, labels.size).toFloat())
            } with minimumCoveragePixels=$minimumCoveragePixels",
        )
        return suppressed
    }

    private fun resolveReplacementLabel(
        touchedNeighbors: IntArray,
        neighborCounts: IntArray,
        touchedNeighborCount: Int,
        fallbackLabel: Int,
    ): Int {
        var bestLabel = fallbackLabel
        var bestCount = 0
        for (index in 0 until touchedNeighborCount) {
            val label = touchedNeighbors[index]
            val count = neighborCounts[label]
            if (count > bestCount) {
                bestCount = count
                bestLabel = label
            }
        }
        return bestLabel
    }

    private fun applyAlignmentModel(
        frame: FrameBuffer,
        alignmentModel: AlignmentModel,
    ): FrameBuffer {
        val hasGlobalAdjustment =
            alignmentModel.globalTransform.dx != 0 ||
                alignmentModel.globalTransform.dy != 0 ||
                abs(alignmentModel.globalTransform.scale - 1f) >= 0.0005f
        val hasLocalAdjustment = alignmentModel.localField != null
        if (!hasGlobalAdjustment && !hasLocalAdjustment) {
            return frame
        }

        val shiftedPixels = IntArray(frame.pixels.size)
        val shiftedGray = FloatArray(frame.gray.size)
        for (y in 0 until frame.height) {
            val targetRow = y * frame.width
            for (x in 0 until frame.width) {
                val coordinate = buildSourceCoordinate(
                    targetX = x.toFloat(),
                    targetY = y.toFloat(),
                    sourceWidth = frame.width,
                    sourceHeight = frame.height,
                    globalTransform = alignmentModel.globalTransform,
                    localField = alignmentModel.localField,
                )
                val sampleX = coordinate.x.roundToInt().coerceIn(0, frame.width - 1)
                val sampleY = coordinate.y.roundToInt().coerceIn(0, frame.height - 1)
                val sourceIndex = sampleY * frame.width + sampleX
                val targetIndex = targetRow + x
                shiftedPixels[targetIndex] = frame.pixels[sourceIndex]
                shiftedGray[targetIndex] = frame.gray[sourceIndex]
            }
        }
        return FrameBuffer(frame.width, frame.height, shiftedPixels, shiftedGray)
    }

    private fun buildSourceCoordinate(
        targetX: Float,
        targetY: Float,
        sourceWidth: Int,
        sourceHeight: Int,
        globalTransform: AlignmentTransform,
        localField: LocalAlignmentField? = null,
        localDx: Float = 0f,
        localDy: Float = 0f,
    ): SampleCoordinate {
        val residualOffset = if (localField == null) {
            Offset2D(localDx, localDy)
        } else {
            val fieldOffset = sampleLocalOffset(localField, targetX, targetY)
            Offset2D(fieldOffset.dx + localDx, fieldOffset.dy + localDy)
        }
        val centerX = (sourceWidth - 1) * 0.5f
        val centerY = (sourceHeight - 1) * 0.5f
        return SampleCoordinate(
            x = centerX + (((targetX - residualOffset.dx) - centerX - globalTransform.dx) / globalTransform.scale),
            y = centerY + (((targetY - residualOffset.dy) - centerY - globalTransform.dy) / globalTransform.scale),
        )
    }

    private fun sampleLocalOffset(
        field: LocalAlignmentField,
        x: Float,
        y: Float,
    ): Offset2D {
        if (field.gridWidth <= 0 || field.gridHeight <= 0) {
            return Offset2D(0f, 0f)
        }
        if (field.gridWidth == 1 || field.gridHeight == 1 || field.imageWidth <= 1 || field.imageHeight <= 1) {
            return Offset2D(0f, 0f)
        }

        val normalizedX = (x.coerceIn(0f, (field.imageWidth - 1).toFloat()) / (field.imageWidth - 1).toFloat()) *
            (field.gridWidth - 1).toFloat()
        val normalizedY = (y.coerceIn(0f, (field.imageHeight - 1).toFloat()) / (field.imageHeight - 1).toFloat()) *
            (field.gridHeight - 1).toFloat()
        val x0 = normalizedX.toInt().coerceIn(0, field.gridWidth - 1)
        val y0 = normalizedY.toInt().coerceIn(0, field.gridHeight - 1)
        val x1 = (x0 + 1).coerceAtMost(field.gridWidth - 1)
        val y1 = (y0 + 1).coerceAtMost(field.gridHeight - 1)
        val tx = (normalizedX - x0.toFloat()).coerceIn(0f, 1f)
        val ty = (normalizedY - y0.toFloat()).coerceIn(0f, 1f)

        var weightedDx = 0f
        var weightedDy = 0f
        var totalWeight = 0f

        fun accumulate(gridX: Int, gridY: Int, weightX: Float, weightY: Float) {
            val nodeIndex = gridY * field.gridWidth + gridX
            val nodeConfidence = field.confidence[nodeIndex]
            if (nodeConfidence <= 0f) {
                return
            }
            val weight = weightX * weightY * nodeConfidence
            weightedDx += field.offsetDx[nodeIndex] * weight
            weightedDy += field.offsetDy[nodeIndex] * weight
            totalWeight += weight
        }

        accumulate(x0, y0, 1f - tx, 1f - ty)
        accumulate(x1, y0, tx, 1f - ty)
        accumulate(x0, y1, 1f - tx, ty)
        accumulate(x1, y1, tx, ty)

        if (totalWeight <= 0.0001f) {
            return Offset2D(0f, 0f)
        }
        return Offset2D(
            dx = weightedDx / totalWeight,
            dy = weightedDy / totalWeight,
        )
    }

    private fun loadFrameBufferFromFile(
        file: File,
        targetWidth: Int? = null,
        targetHeight: Int? = null,
    ): FrameBuffer {
        val decodedBitmap = BitmapFactory.decodeFile(file.absolutePath)
            ?: throw IllegalStateException("Unable to decode frame file: ${file.absolutePath}")
        val normalizedBitmap = if (targetWidth != null && targetHeight != null) {
            normalizeFrame(decodedBitmap, targetWidth, targetHeight)
        } else {
            ensureArgb8888(decodedBitmap)
        }
        return try {
            bitmapToFrameBuffer(normalizedBitmap)
        } finally {
            if (normalizedBitmap !== decodedBitmap && !normalizedBitmap.isRecycled) {
                normalizedBitmap.recycle()
            }
            if (!decodedBitmap.isRecycled) {
                decodedBitmap.recycle()
            }
        }
    }

    private fun loadColorFrameFromFile(
        file: File,
        targetWidth: Int? = null,
        targetHeight: Int? = null,
    ): ColorFrameBuffer {
        val decodedBitmap = BitmapFactory.decodeFile(file.absolutePath)
            ?: throw IllegalStateException("Unable to decode frame file: ${file.absolutePath}")
        val normalizedBitmap = if (targetWidth != null && targetHeight != null) {
            normalizeFrame(decodedBitmap, targetWidth, targetHeight)
        } else {
            ensureArgb8888(decodedBitmap)
        }
        return try {
            bitmapToColorFrameBuffer(normalizedBitmap)
        } finally {
            if (normalizedBitmap !== decodedBitmap && !normalizedBitmap.isRecycled) {
                normalizedBitmap.recycle()
            }
            if (!decodedBitmap.isRecycled) {
                decodedBitmap.recycle()
            }
        }
    }

    private inline fun Array<IntArray>.countIndexed(
        predicate: (index: Int, value: IntArray) -> Boolean,
    ): Int {
        var count = 0
        for (index in indices) {
            if (predicate(index, this[index])) {
                count += 1
            }
        }
        return count
    }

    private fun encodeFrameBufferToJpeg(frame: FrameBuffer): ByteArray {
        val bitmap = Bitmap.createBitmap(frame.width, frame.height, Bitmap.Config.ARGB_8888).apply {
            setPixels(frame.pixels, 0, frame.width, 0, 0, frame.width, frame.height)
        }
        return ByteArrayOutputStream().use { output ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, STACK_JPEG_QUALITY, output)
            bitmap.recycle()
            output.toByteArray()
        }
    }

    private fun saveBitmapJpeg(
        bitmap: Bitmap,
        outputFile: File,
        quality: Int,
    ) {
        FileOutputStream(outputFile).use { stream ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, quality, stream)
            stream.flush()
        }
    }

    private fun resolveMaxStackEdge(frameCount: Int): Int {
        return when {
            frameCount >= 24 -> MAX_STACK_EDGE_EXTREME
            frameCount >= 18 -> MAX_STACK_EDGE_HIGH
            frameCount >= 12 -> MAX_STACK_EDGE_MEDIUM
            else -> MAX_STACK_EDGE
        }
    }

    private fun resolveTargetDimensions(
        frame: Bitmap,
        maxEdge: Int,
    ): Pair<Int, Int> {
        val width = max(1, frame.width)
        val height = max(1, frame.height)
        val largestEdge = max(width, height)
        if (largestEdge <= maxEdge) {
            return width to height
        }

        val scale = maxEdge.toFloat() / largestEdge.toFloat()
        val targetWidth = max(1, (width * scale).roundToInt())
        val targetHeight = max(1, (height * scale).roundToInt())
        return targetWidth to targetHeight
    }

    private fun normalizeFrame(
        frame: Bitmap,
        targetWidth: Int,
        targetHeight: Int,
    ): Bitmap {
        val normalized = ensureArgb8888(frame)
        if (normalized.width == targetWidth && normalized.height == targetHeight) {
            return normalized
        }

        val scaled = Bitmap.createScaledBitmap(normalized, targetWidth, targetHeight, true)
        if (scaled !== normalized && normalized !== frame && !normalized.isRecycled) {
            normalized.recycle()
        }
        return scaled
    }

    private fun ensureArgb8888(bitmap: Bitmap): Bitmap {
        if (bitmap.config == Bitmap.Config.ARGB_8888) {
            return bitmap
        }
        return bitmap.copy(Bitmap.Config.ARGB_8888, false)
    }

    private fun bitmapToFrameBuffer(bitmap: Bitmap): FrameBuffer {
        val pixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        val gray = pixelsToGray(pixels)
        return FrameBuffer(bitmap.width, bitmap.height, pixels, gray)
    }

    private fun bitmapToColorFrameBuffer(bitmap: Bitmap): ColorFrameBuffer {
        val pixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        return ColorFrameBuffer(bitmap.width, bitmap.height, pixels)
    }

    private fun reportProgress(
        onProgress: ((Int) -> Unit)?,
        progress: Int,
    ) {
        onProgress?.invoke(progress.coerceIn(0, 100))
    }

    private fun reportLog(
        onLog: ((String) -> Unit)?,
        message: String,
    ) {
        onLog?.invoke(message)
    }

    private fun formatScore(value: Float): String {
        return String.format(Locale.US, "%.4f", value)
    }

    private fun formatScale(value: Float): String {
        return String.format(Locale.US, "%.4f", value)
    }

    private fun formatPercent(value: Float): String {
        return String.format(Locale.US, "%.1f%%", value * 100f)
    }

    private fun focusMeasure(
        gray: FloatArray,
        width: Int,
        height: Int,
    ): FloatArray {
        val scores = FloatArray(gray.size)
        if (width < 3 || height < 3) {
            return scores
        }

        for (y in 1 until height - 1) {
            val row = y * width
            val rowAbove = row - width
            val rowBelow = row + width
            for (x in 1 until width - 1) {
                val center = gray[row + x]
                val left = gray[row + x - 1]
                val right = gray[row + x + 1]
                val up = gray[rowAbove + x]
                val down = gray[rowBelow + x]
                val laplacian = abs((4f * center) - left - right - up - down)
                val gradient = 0.25f * (abs(right - left) + abs(down - up))
                scores[row + x] = laplacian + gradient
            }
        }

        for (x in 0 until width) {
            scores[x] = scores[width + x]
            scores[(height - 1) * width + x] = scores[(height - 2) * width + x]
        }
        for (y in 0 until height) {
            val row = y * width
            scores[row] = scores[row + 1]
            scores[row + width - 1] = scores[row + width - 2]
        }
        return scores
    }

    private fun unsharpMask(
        pixels: IntArray,
        width: Int,
        height: Int,
    ): IntArray {
        if (pixels.isEmpty() || width * height > 6_000_000) {
            return pixels
        }
        val blurred = boxBlur(pixels, width, height)
        for (index in pixels.indices) {
            val original = pixels[index]
            val blur = blurred[index]
            val a = (original ushr 24) and 0xFF
            val r = (((original ushr 16) and 0xFF) * 3 - ((blur ushr 16) and 0xFF) * 2).coerceIn(0, 255)
            val g = (((original ushr 8) and 0xFF) * 3 - ((blur ushr 8) and 0xFF) * 2).coerceIn(0, 255)
            val b = ((original and 0xFF) * 3 - (blur and 0xFF) * 2).coerceIn(0, 255)
            pixels[index] = (a shl 24) or (r shl 16) or (g shl 8) or b
        }
        return pixels
    }

    private fun boxBlur(
        pixels: IntArray,
        width: Int,
        height: Int,
    ): IntArray {
        val temp = IntArray(pixels.size)
        val blurred = IntArray(pixels.size)
        val radius = 1
        val kernelSize = radius * 2 + 1

        for (y in 0 until height) {
            val row = y * width
            for (x in 0 until width) {
                var a = 0
                var r = 0
                var g = 0
                var b = 0
                for (dx in -radius..radius) {
                    val sample = pixels[row + reflectIndex(x + dx, width)]
                    a += (sample ushr 24) and 0xFF
                    r += (sample ushr 16) and 0xFF
                    g += (sample ushr 8) and 0xFF
                    b += sample and 0xFF
                }
                temp[row + x] =
                    ((a / kernelSize) shl 24) or
                    ((r / kernelSize) shl 16) or
                    ((g / kernelSize) shl 8) or
                    (b / kernelSize)
            }
        }

        for (y in 0 until height) {
            for (x in 0 until width) {
                var a = 0
                var r = 0
                var g = 0
                var b = 0
                for (dy in -radius..radius) {
                    val sample = temp[reflectIndex(y + dy, height) * width + x]
                    a += (sample ushr 24) and 0xFF
                    r += (sample ushr 16) and 0xFF
                    g += (sample ushr 8) and 0xFF
                    b += sample and 0xFF
                }
                blurred[y * width + x] =
                    ((a / kernelSize) shl 24) or
                    ((r / kernelSize) shl 16) or
                    ((g / kernelSize) shl 8) or
                    (b / kernelSize)
            }
        }

        return blurred
    }

    private fun pixelsToGray(pixels: IntArray): FloatArray {
        val gray = FloatArray(pixels.size)
        for (index in pixels.indices) {
            val pixel = pixels[index]
            val red = (pixel ushr 16) and 0xFF
            val green = (pixel ushr 8) and 0xFF
            val blue = pixel and 0xFF
            gray[index] = ((red * 0.299f) + (green * 0.587f) + (blue * 0.114f)) / 255f
        }
        return gray
    }

    private fun downsampleGray(
        gray: FloatArray,
        width: Int,
        height: Int,
        maxEdge: Int,
    ): GrayImage {
        val largestEdge = max(width, height)
        if (largestEdge <= maxEdge) {
            return GrayImage(width, height, gray.copyOf(), 1f, 1f)
        }

        val scale = maxEdge.toFloat() / largestEdge.toFloat()
        val targetWidth = max(1, (width * scale).roundToInt())
        val targetHeight = max(1, (height * scale).roundToInt())
        val target = FloatArray(targetWidth * targetHeight)
        val scaleX = width.toFloat() / targetWidth.toFloat()
        val scaleY = height.toFloat() / targetHeight.toFloat()
        val sourceImage = GrayImage(width, height, gray, 1f, 1f)
        for (y in 0 until targetHeight) {
            val sourceY = (y + 0.5f) * scaleY - 0.5f
            val targetRow = y * targetWidth
            for (x in 0 until targetWidth) {
                val sourceX = (x + 0.5f) * scaleX - 0.5f
                target[targetRow + x] = sampleGrayBilinear(sourceImage, sourceX, sourceY)
            }
        }
        return GrayImage(
            width = targetWidth,
            height = targetHeight,
            values = target,
            scaleX = width.toFloat() / targetWidth.toFloat(),
            scaleY = height.toFloat() / targetHeight.toFloat(),
        )
    }

    private fun sampleGrayBilinear(
        image: GrayImage,
        x: Float,
        y: Float,
    ): Float {
        val x0 = x.toInt().coerceIn(0, image.width - 1)
        val y0 = y.toInt().coerceIn(0, image.height - 1)
        val x1 = (x0 + 1).coerceAtMost(image.width - 1)
        val y1 = (y0 + 1).coerceAtMost(image.height - 1)
        val tx = (x - x0.toFloat()).coerceIn(0f, 1f)
        val ty = (y - y0.toFloat()).coerceIn(0f, 1f)

        val topLeft = image.values[y0 * image.width + x0]
        val topRight = image.values[y0 * image.width + x1]
        val bottomLeft = image.values[y1 * image.width + x0]
        val bottomRight = image.values[y1 * image.width + x1]
        val top = topLeft + (topRight - topLeft) * tx
        val bottom = bottomLeft + (bottomRight - bottomLeft) * tx
        return top + (bottom - top) * ty
    }

    private fun reflectIndex(
        value: Int,
        limit: Int,
    ): Int {
        if (limit <= 1) {
            return 0
        }
        return when {
            value < 0 -> -value
            value >= limit -> (limit - 1) - (value - limit + 1)
            else -> value
        }.coerceIn(0, limit - 1)
    }
}

private data class FrameBuffer(
    val width: Int,
    val height: Int,
    val pixels: IntArray,
    val gray: FloatArray,
)

private data class ColorFrameBuffer(
    val width: Int,
    val height: Int,
    val pixels: IntArray,
)

private data class GrayImage(
    val width: Int,
    val height: Int,
    val values: FloatArray,
    val scaleX: Float,
    val scaleY: Float,
)

private data class AlignmentTransform(
    val dx: Int,
    val dy: Int,
    val scale: Float,
) {
    fun scaled(
        scaleX: Float,
        scaleY: Float,
    ): AlignmentTransform {
        val translationScale = (scaleX + scaleY) * 0.5f
        return AlignmentTransform(
            dx = (dx * scaleX).roundToInt(),
            dy = (dy * scaleY).roundToInt(),
            scale = 1f + (scale - 1f) * translationScale,
        )
    }
}

private data class AlignmentModel(
    val globalTransform: AlignmentTransform,
    val localField: LocalAlignmentField? = null,
) {
    fun scaled(
        scaleX: Float,
        scaleY: Float,
        targetWidth: Int,
        targetHeight: Int,
    ): AlignmentModel {
        return AlignmentModel(
            globalTransform = globalTransform.scaled(scaleX, scaleY),
            localField = localField?.scaled(
                scaleX = scaleX,
                scaleY = scaleY,
                targetWidth = targetWidth,
                targetHeight = targetHeight,
            ),
        )
    }
}

private data class LocalAlignmentField(
    val imageWidth: Int,
    val imageHeight: Int,
    val gridWidth: Int,
    val gridHeight: Int,
    val offsetDx: FloatArray,
    val offsetDy: FloatArray,
    val confidence: FloatArray,
    val acceptedNodeCount: Int,
    val averageImprovement: Float,
) {
    fun scaled(
        scaleX: Float,
        scaleY: Float,
        targetWidth: Int,
        targetHeight: Int,
    ): LocalAlignmentField {
        val scaledDx = FloatArray(offsetDx.size) { index -> offsetDx[index] * scaleX }
        val scaledDy = FloatArray(offsetDy.size) { index -> offsetDy[index] * scaleY }
        return LocalAlignmentField(
            imageWidth = targetWidth,
            imageHeight = targetHeight,
            gridWidth = gridWidth,
            gridHeight = gridHeight,
            offsetDx = scaledDx,
            offsetDy = scaledDy,
            confidence = confidence.copyOf(),
            acceptedNodeCount = acceptedNodeCount,
            averageImprovement = averageImprovement,
        )
    }
}

private data class Offset2D(
    val dx: Float,
    val dy: Float,
)

private data class SampleCoordinate(
    val x: Float,
    val y: Float,
)

private data class AlignmentEstimate(
    val transform: AlignmentTransform,
    val meanAbsDiff: Float,
)

private data class SelectionResult(
    val labelMap: IntArray,
)
