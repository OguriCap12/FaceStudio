package com.example.facestudio

import android.content.Context
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

private const val HF = "https://huggingface.co/facefusion/models-3.0.0/resolve/main/"
/** Big cores only: the phone measured 4 threads clearly faster than 8 (the small cores slow every step down). */
const val AI_THREADS = 4

/** Downloads the AI models into the app's storage the first time (about 1.1 GB); later runs use them offline. */
fun ensureAi(ctx: Context, onProgress: (Float) -> Unit) {
    val dir = File(ctx.filesDir, "ai").apply { mkdirs() }
    File(dir, "emap.bin").let { f -> if (!f.exists()) ctx.assets.open("emap.bin").use { i -> f.outputStream().use { i.copyTo(it) } } }
    val urls = (AI_FILES + FIND_FILES).associateWith { HF + it } + (LAMA_FILE to "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx")
    val todo = urls.keys.filter { !File(dir, it).exists() }
    dir.listFiles()?.forEach { if (it.name.endsWith(".onnx") && it.name !in urls) it.delete() } // old models from earlier versions
    todo.forEachIndexed { k, name ->
        val c = URL(urls.getValue(name)).openConnection() as HttpURLConnection
        c.connectTimeout = 20_000; c.readTimeout = 60_000
        val total = c.contentLengthLong; val part = File(dir, "$name.part"); var got = 0L
        c.inputStream.use { i -> part.outputStream().use { o ->
            val buf = ByteArray(1 shl 16)
            while (true) { val r = i.read(buf); if (r < 0) break; o.write(buf, 0, r); got += r
                if (total > 0) onProgress((k + got.toFloat() / total) / todo.size) }
        } }
        c.disconnect()
        if (total > 0 && got != total) { part.delete(); error("The AI model download was cut off. Check the internet and try again.") }
        part.renameTo(File(dir, name))
    }
}
