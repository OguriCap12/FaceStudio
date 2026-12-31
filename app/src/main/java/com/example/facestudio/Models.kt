package com.example.facestudio

import android.content.Context
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

private const val HF = "https://huggingface.co/facefusion/models-3.0.0/resolve/main/"

/** Downloads the AI models into the app's storage the first time (about 790 MB); later runs use them offline. */
fun ensureAi(ctx: Context, onProgress: (Float) -> Unit) {
    val dir = File(ctx.filesDir, "ai").apply { mkdirs() }
    File(dir, "emap.bin").let { f -> if (!f.exists()) ctx.assets.open("emap.bin").use { i -> f.outputStream().use { i.copyTo(it) } } }
    val todo = AI_FILES.filter { !File(dir, it).exists() }
    todo.forEachIndexed { k, name ->
        val c = URL(HF + name).openConnection() as HttpURLConnection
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
