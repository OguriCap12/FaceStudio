// Photo edit with FLUX.2 [klein] 4B (Apache-2.0) GGUF through stable-diffusion.cpp: up to 768 px, the photo as reference.
package com.example.facestudio

import android.content.Context
import android.graphics.Bitmap
import com.llmhub.llmhub.videogen.SdCppNative
import java.io.File

object KleinNative {
    external fun edit(model: String, diffusion: String, llm: String, vae: String, backend: String, threads: Int,
                      prompt: String, negative: String, rgb: ByteArray, mask: ByteArray?, asReference: Boolean,
                      width: Int, height: Int, steps: Int, cfg: Float, strength: Float, seed: Long): ByteArray?
    external fun lastError(): String
}

private val KLEIN = mapOf(
    "flux-2-klein-4b-Q4_0.gguf" to "https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/3b1f5a9dc3abb32238b053aeb3d823c30afdacbd/flux-2-klein-4b-Q4_0.gguf",
    "Qwen3-4B-Q4_0.gguf" to "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q4_0.gguf",
    "flux2-vae.safetensors" to "https://huggingface.co/unsloth/FLUX.2-VAE/resolve/bda21a63a9d498e7e718221c75f0a7fed443369f/split_files/vae/flux2-vae.safetensors")

fun ensureKlein(ctx: Context, onProgress: (Float) -> Unit): File {
    File(ctx.filesDir, "flux").deleteRecursively() // the old 256 px editor (7.5 GB) is no longer used
    val dir = File(ctx.filesDir, "klein").apply { mkdirs() }
    val todo = KLEIN.filterKeys { !File(dir, it).exists() }
    if (todo.isNotEmpty() && dir.usableSpace < 5_700_000_000L)
        error("Photo editing needs about 5.5 GB free storage. Free up space and try again.")
    download(dir, todo, onProgress)
    return dir
}

/** Edits [photo] (long side 768 px) as [prompt] says. If the GPU closed the app last time, runs on the CPU. */
fun kleinEdit(dir: File, photo: Bitmap, prompt: String): Bitmap {
    SdCppNative.ensureLoaded()
    val s = 768f / maxOf(photo.width, photo.height)
    val w = ((photo.width * s).toInt() / 64 * 64).coerceAtLeast(64); val h = ((photo.height * s).toInt() / 64 * 64).coerceAtLeast(64)
    val rgb = toRgb(Bitmap.createScaledBitmap(photo, w, h, true))
    // A native GPU crash cannot be caught: mark the try, and fall back to the CPU if the app died during it.
    val marker = File(dir, "gpu_trying"); val gpuBad = File(dir, "gpu_bad")
    if (marker.exists()) { gpuBad.createNewFile(); marker.delete() }
    val gpu = !gpuBad.exists() && SdCppNative.nativeListDevices().contains("Vulkan")
    if (gpu) marker.createNewFile()
    val out = try {
        KleinNative.edit("", File(dir, KLEIN.keys.elementAt(0)).path, File(dir, KLEIN.keys.elementAt(1)).path, File(dir, KLEIN.keys.elementAt(2)).path,
            if (gpu) "te=CPU,diffusion=Vulkan0,vae=CPU" else "CPU", AI_THREADS, prompt, "", rgb, null, true, w, h, 4, 1f, 1f,
            (0..Int.MAX_VALUE).random().toLong())
    } finally { marker.delete() }
        ?: error(KleinNative.lastError().ifBlank { "Photo edit failed" })
    return toBitmap(out, w, h)
}

fun toBitmap(rgb: ByteArray, w: Int, h: Int): Bitmap = Bitmap.createBitmap(IntArray(w * h) { i ->
    (255 shl 24) or ((rgb[i * 3].toInt() and 255) shl 16) or ((rgb[i * 3 + 1].toInt() and 255) shl 8) or (rgb[i * 3 + 2].toInt() and 255) }, w, h, Bitmap.Config.ARGB_8888)

fun toRgb(b: Bitmap): ByteArray {
    val px = IntArray(b.width * b.height).also { b.getPixels(it, 0, b.width, 0, 0, b.width, b.height) }
    return ByteArray(px.size * 3).also { o -> for (i in px.indices) { o[i * 3] = (px[i] shr 16).toByte(); o[i * 3 + 1] = (px[i] shr 8).toByte(); o[i * 3 + 2] = px[i].toByte() } }
}

// Fast editor: Stable Diffusion 1.5 (CreativeML OpenRAIL-M), img2img and inpainting at 512x512.
private const val SD15 = "sd15-q8_0.gguf"
private const val SD15_URL = "https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF/resolve/031b5f5df991f511b3f5fa8fed6d99048ababb69/stable-diffusion-v1-5-pruned-emaonly-Q8_0.gguf"

fun ensureSd15(ctx: Context, onProgress: (Float) -> Unit): File {
    val dir = File(ctx.filesDir, "sd15").apply { mkdirs() }
    if (!File(dir, SD15).exists()) {
        if (dir.usableSpace < 2_000_000_000L) error("The fast editor needs about 2 GB free storage. Free up space and try again.")
        download(dir, mapOf(SD15 to SD15_URL), onProgress)
    }
    return dir
}

/** [photo] is center-cropped to 512x512. [mask]: 512x512, white = change this area, or null for the whole photo. */
fun sd15Edit(dir: File, photo: Bitmap, mask: Bitmap?, prompt: String, strength: Float, steps: Int): Bitmap {
    SdCppNative.ensureLoaded()
    val sq = square512(photo)
    val m = mask?.let { b -> val px = IntArray(512 * 512).also { b.getPixels(it, 0, 512, 0, 0, 512, 512) }
        ByteArray(px.size) { i -> if ((px[i] shr 16 and 255) > 127) 255.toByte() else 0 } }
    val marker = File(dir, "gpu_trying"); val gpuBad = File(dir, "gpu_bad")
    if (marker.exists()) { gpuBad.createNewFile(); marker.delete() }
    val gpu = !gpuBad.exists() && SdCppNative.nativeListDevices().contains("Vulkan")
    if (gpu) marker.createNewFile()
    val out = try {
        KleinNative.edit(File(dir, SD15).path, "", "", "", if (gpu) "te=CPU,diffusion=Vulkan0,vae=CPU" else "CPU", AI_THREADS,
            prompt, "blurry, lowres, bad anatomy, deformed, extra fingers, watermark, text", toRgb(sq), m, false,
            512, 512, steps, 7f, strength, (0..Int.MAX_VALUE).random().toLong())
    } finally { marker.delete() }
        ?: error(KleinNative.lastError().ifBlank { "Photo edit failed" })
    return toBitmap(out, 512, 512)
}

fun square512(b: Bitmap): Bitmap {
    val s = minOf(b.width, b.height)
    return Bitmap.createScaledBitmap(Bitmap.createBitmap(b, (b.width - s) / 2, (b.height - s) / 2, s, s), 512, 512, true)
}
