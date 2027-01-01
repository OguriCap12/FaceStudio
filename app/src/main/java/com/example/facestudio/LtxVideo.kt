// Photo + prompt -> video with LTX-Video 2B 0.9.8 distilled (LTXV Open Weights License), on the GPU (Vulkan)
// through stable-diffusion.cpp as built by LLM Hub (PolyForm Noncommercial). Follows LLM Hub's SdCppLtxVideoRuntime.
package com.example.facestudio

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import com.llmhub.llmhub.videogen.SdCppNative
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

private const val LTX_HF = "https://huggingface.co/calcuis/ltxv-gguf/resolve/0990265881485e3419312141f6a1974ab2f7a4c6/"
private val LTX_FILES = listOf("ltxv-2b-0.9.8-distilled-q4_0.gguf", "t5xxl_fp16-q4_0.gguf", "ltxv_0.9.5_vae_fp16.safetensors")
/** The distilled model's own 8-step sigma grid ("allowed_inference_steps"), plus the final 0. */
private val SIGMAS = floatArrayOf(1.0f, 0.9937f, 0.9875f, 0.9812f, 0.975f, 0.9094f, 0.725f, 0.4219f, 0f)
const val VIDEO_FPS = 24
// Overnight "best" mode: Wan 2.2 TI2V-5B Turbo (Apache-2.0), 4 steps, CFG 1. Pinned revisions.
private val WAN_URLS = mapOf(
    "wan2.2-ti2v-5b-turbo-q4_0.gguf" to "https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF/resolve/9873ba175b4b204a81f4a43c9644e6c385ee4459/Wan2_2-TI2V-5B-Turbo-Q4_0.gguf",
    "umt5-xxl-encoder-q4_k_m.gguf" to "https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7/umt5-xxl-encoder-Q4_K_M.gguf",
    "wan2.2_vae.safetensors" to "https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF/resolve/57437632ddd08bdcbd1508c866aa22e126ed51d2/VAE/Wan2.2_VAE.safetensors")

fun ensureWan(ctx: Context, onProgress: (Float) -> Unit): File {
    val dir = File(ctx.filesDir, "wan").apply { mkdirs() }
    val todo = WAN_URLS.filterKeys { !File(dir, it).exists() }
    if (todo.isNotEmpty() && dir.usableSpace < 8_500_000_000L)
        error("Best-quality video needs about 8 GB free storage. Free up space and try again.")
    download(dir, todo, onProgress)
    return dir
}

fun ensureLtx(ctx: Context, onProgress: (Float) -> Unit): File {
    val dir = File(ctx.filesDir, "ltx").apply { mkdirs() }
    val todo = LTX_FILES.filter { !File(dir, it).exists() }
    if (todo.isNotEmpty() && dir.usableSpace < 7_500_000_000L)
        error("Photo to video needs about 7 GB free storage. Free up space and try again.")
    download(dir, todo.associateWith { LTX_HF + it }, onProgress)
    return dir
}

/** Makes a [frames]-frame clip (8k+1: 25 = 1 s, 121 = 5 s) that starts on [photo] and does what [prompt] says. */
fun ltxVideo(ctx: Context, dir: File, photo: Bitmap, src: Uri, prompt: String, frames: Int, best: Boolean,
             onStatus: (String, Float) -> Unit): File {
    val files = if (best) WAN_URLS.keys.toList() else LTX_FILES
    SdCppNative.ensureLoaded()
    android.system.Os.setenv("GGML_OPENCL_KERNEL_CACHE_DIR", File(ctx.cacheDir, "ggml-cl-cache").absolutePath, false)
    val (w, h) = (if (best) 1280 to 704 else 512 to 320).let { (a, b) -> if (photo.height > photo.width) b to a else a to b }
    onStatus("Loading the video AI…", 0f)
    // T5 on the CPU (some mobile Vulkan drivers fail on its K-quant matmuls); transformer and VAE on the GPU.
    val gpu = SdCppNative.nativeListDevices().contains("Vulkan")
    val h0 = SdCppNative.nativeCreate(File(dir, files[0]).path, File(dir, files[1]).path, File(dir, files[2]).path,
        if (gpu) "te=CPU,diffusion=Vulkan0,vae=Vulkan0" else "CPU", AI_THREADS, !gpu, "")
    if (h0 == 0L) error(SdCppNative.nativeLastError().ifBlank { "Could not load the video AI" })
    try {
        val t0 = System.currentTimeMillis()
        fun min() = (System.currentTimeMillis() - t0) / 60000
        val init = fit(photo, w, h)
        val out = SdCppNative.nativeGenerate(h0, prompt, "worst quality, inconsistent motion, blurry, jittery, distorted",
            w, h, frames, VIDEO_FPS, if (best) 4 else SIGMAS.size - 1, 1f, (0..Int.MAX_VALUE).random().toLong(), if (best) null else SIGMAS,
            rgb(init), w, h, 1f, null, null, null,
            object : SdCppNative.Callback {
                override fun onProgress(step: Int, steps: Int) =
                    onStatus("Making the video: step $step/$steps (${min()} min${if (gpu) "" else ", on the CPU: no GPU found"})", .05f + .85f * step / steps)
                override fun onStage(stage: Int) = when (stage) {
                    SdCppNative.STAGE_ENCODING_PROMPT -> onStatus("Reading your prompt…", .03f)
                    SdCppNative.STAGE_DECODING -> onStatus("Turning it into frames… (${min()} min)", .92f)
                    else -> Unit
                }
            }) ?: error(SdCppNative.nativeLastError().ifBlank { "Video generation failed" })
        val head = ByteBuffer.wrap(out[0]).order(ByteOrder.LITTLE_ENDIAN)
        val ow = head.int; val oh = head.int; val fps = head.int.takeIf { it > 0 } ?: VIDEO_FPS
        onStatus("Saving…", .98f)
        val file = File(ctx.cacheDir, "faceStudioVideo_${System.currentTimeMillis()}.mp4")
        val wr = Mp4Writer(file, ow, oh, fps, ctx, src) // src is a photo: no sound track is found, video only
        val px = IntArray(ow * oh)
        for (k in 1 until out.size) {
            val f = out[k]
            for (q in px.indices) px[q] = (255 shl 24) or ((f[q * 3].toInt() and 255) shl 16) or ((f[q * 3 + 1].toInt() and 255) shl 8) or (f[q * 3 + 2].toInt() and 255)
            wr.write(Bitmap.createBitmap(px, ow, oh, Bitmap.Config.ARGB_8888))
        }
        wr.finish()
        return file
    } finally { SdCppNative.nativeFree(h0) }
}

private fun fit(s: Bitmap, w: Int, h: Int): Bitmap {
    val r = w.toFloat() / h
    val (cw, ch) = if (s.width.toFloat() / s.height > r) (s.height * r).toInt() to s.height else s.width to (s.width / r).toInt()
    return Bitmap.createScaledBitmap(Bitmap.createBitmap(s, (s.width - cw) / 2, (s.height - ch) / 2, cw, ch), w, h, true)
}

private fun rgb(b: Bitmap): ByteArray {
    val p = IntArray(b.width * b.height); b.getPixels(p, 0, b.width, 0, 0, b.width, b.height)
    return ByteArray(p.size * 3).also { o -> for (i in p.indices) { o[i * 3] = (p[i] shr 16).toByte(); o[i * 3 + 1] = (p[i] shr 8).toByte(); o[i * 3 + 2] = p[i].toByte() } }
}
