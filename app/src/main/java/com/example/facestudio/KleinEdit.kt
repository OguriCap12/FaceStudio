// Photo edit with FLUX.2 [klein] 4B (Apache-2.0) GGUF through stable-diffusion.cpp: up to 768 px, the photo as reference.
package com.example.facestudio

import android.content.Context
import android.graphics.Bitmap
import com.llmhub.llmhub.videogen.SdCppNative
import java.io.File

object KleinNative {
    external fun edit(diffusion: String, llm: String, vae: String, backend: String, threads: Int, prompt: String,
                      rgb: ByteArray, width: Int, height: Int, steps: Int, seed: Long): ByteArray?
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
    val img = Bitmap.createScaledBitmap(photo, w, h, true)
    val px = IntArray(w * h).also { img.getPixels(it, 0, w, 0, 0, w, h) }
    val rgb = ByteArray(px.size * 3).also { o -> for (i in px.indices) { o[i * 3] = (px[i] shr 16).toByte(); o[i * 3 + 1] = (px[i] shr 8).toByte(); o[i * 3 + 2] = px[i].toByte() } }
    // A native GPU crash cannot be caught: mark the try, and fall back to the CPU if the app died during it.
    val marker = File(dir, "gpu_trying"); val gpuBad = File(dir, "gpu_bad")
    if (marker.exists()) { gpuBad.createNewFile(); marker.delete() }
    val gpu = !gpuBad.exists() && SdCppNative.nativeListDevices().contains("Vulkan")
    if (gpu) marker.createNewFile()
    val out = try {
        KleinNative.edit(File(dir, KLEIN.keys.elementAt(0)).path, File(dir, KLEIN.keys.elementAt(1)).path, File(dir, KLEIN.keys.elementAt(2)).path,
            if (gpu) "te=CPU,diffusion=Vulkan0,vae=CPU" else "CPU", AI_THREADS, prompt, rgb, w, h, 4, (0..Int.MAX_VALUE).random().toLong())
    } finally { marker.delete() }
        ?: error(KleinNative.lastError().ifBlank { "Photo edit failed" })
    val o = IntArray(w * h) { i -> (255 shl 24) or ((out[i * 3].toInt() and 255) shl 16) or ((out[i * 3 + 1].toInt() and 255) shl 8) or (out[i * 3 + 2].toInt() and 255) }
    return Bitmap.createBitmap(o, w, h, Bitmap.Config.ARGB_8888)
}
