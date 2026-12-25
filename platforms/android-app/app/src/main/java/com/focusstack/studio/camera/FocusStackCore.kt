package com.focusstack.studio.camera

import java.io.File

/**
 * The stacking core, written in Rust. Its source is in `rust/`, the part for Android in
 * `rust/android/`. The names here must fit to the functions there.
 */
object FocusStackCore {
    init {
        System.loadLibrary("focus_stack_android")
    }

    private class Listener(
        private val progress: (Int) -> Unit,
        private val log: (String) -> Unit,
    ) {
        @Suppress("unused") // called from Rust
        fun onProgress(percent: Int) = progress(percent.coerceIn(0, 100))

        @Suppress("unused") // called from Rust
        fun onLog(message: String) = log(message)
    }

    /**
     * Makes one picture that is sharp everywhere. The files can have any order, [focusPositions]
     * tells in dioptres where each of them is focused.
     *
     * @throws IllegalStateException if the frames cannot be stacked, with the reason
     */
    fun stackFilesToJpeg(
        frameFiles: List<File>,
        focusPositions: List<Float>,
        stackingMode: String,
        cacheDirectory: File,
        onProgress: (Int) -> Unit,
        onLog: (String) -> Unit,
    ): ByteArray {
        require(frameFiles.size == focusPositions.size) {
            "Focus-position count must match the frame count."
        }
        val outputFile = File.createTempFile("focus-stack-", ".jpg", cacheDirectory)
        return try {
            nativeStack(
                files = paths(frameFiles),
                places = focusPositions.toFloatArray(),
                slices = stackingMode == "B",
                output = outputFile.absolutePath,
                listener = Listener(onProgress, onLog),
            )
            outputFile.readBytes()
        } finally {
            outputFile.delete()
        }
    }

    /** Focus positions between those of the frames where a further photo would show more detail. */
    fun suggestSupplementalFocusPositions(
        frameFiles: List<File>,
        focusPositions: List<Float>,
        maxSupplemental: Int,
    ): List<Float> {
        return nativeGaps(paths(frameFiles), focusPositions.toFloatArray(), maxSupplemental).toList()
    }

    private fun paths(files: List<File>): Array<String> {
        return files.map { file -> file.absolutePath }.toTypedArray()
    }

    @JvmStatic
    private external fun nativeStack(
        files: Array<String>,
        places: FloatArray,
        slices: Boolean,
        output: String,
        listener: Any,
    )

    @JvmStatic
    private external fun nativeGaps(files: Array<String>, places: FloatArray, most: Int): FloatArray
}
