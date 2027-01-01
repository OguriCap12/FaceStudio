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
    download(dir, todo.associateWith { urls.getValue(it) }, onProgress)
}

/** Downloads each file into [dir]; a cut-off download resumes where it stopped next time. */
fun download(dir: File, urls: Map<String, String>, onProgress: (Float) -> Unit) {
    urls.entries.forEachIndexed { k, (name, url) ->
        val part = File(dir, "$name.part"); var got = part.length()
        val c = URL(url).openConnection() as HttpURLConnection
        c.connectTimeout = 20_000; c.readTimeout = 60_000
        if (got > 0) c.setRequestProperty("Range", "bytes=$got-")
        if (c.responseCode != 206) got = 0 // server sent the whole file: start over
        val total = got + c.contentLengthLong
        c.inputStream.use { i -> java.io.FileOutputStream(part, got > 0).use { o ->
            val buf = ByteArray(1 shl 16)
            while (true) { val r = i.read(buf); if (r < 0) break; o.write(buf, 0, r); got += r
                if (total > 0) onProgress((k + got.toFloat() / total) / urls.size) }
        } }
        c.disconnect()
        if (total > 0 && got != total) error("The AI model download was cut off. Check the internet and tap again to resume.")
        part.renameTo(File(dir, name))
    }
}
