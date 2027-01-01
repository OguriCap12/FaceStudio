package com.example.facestudio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.ActivityManager
import android.content.Context
import java.io.File
import java.nio.FloatBuffer

/**
 * Speed test: times each AI model the app uses on this phone (blank inputs; speed does not depend on the picture),
 * runs the swap model for 2 minutes to see how much heat slows it, and reports memory.
 * Replaces guesses with real numbers for planning the photo and video features.
 */
fun speedTest(ctx: Context, say: (String) -> Unit) {
    ensureAi(ctx) { f -> say("Downloading the AI models first… ${(f * 100).toInt()}%") }
    val dir = File(ctx.filesDir, "ai"); val env = OrtEnvironment.getEnvironment(); val out = StringBuilder()
    val am = ctx.getSystemService(ActivityManager::class.java); val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
    out.append("RAM ${mi.totalMem shr 20} MB, free ${mi.availMem shr 20} MB, cores ${Runtime.getRuntime().availableProcessors()}\n")
    fun t(vararg shape: Long) = OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(shape.fold(1L) { a, b -> a * b }.toInt()) { .5f }), shape)
    val models = listOf(
        Triple("Face finder", FIND_FILES[0], mapOf("input" to longArrayOf(1, 3, 640, 640))),
        Triple("68 points", FIND_FILES[1], mapOf("input" to longArrayOf(1, 3, 256, 256))),
        Triple("Face swap", AI_FILES[1], mapOf("target" to longArrayOf(1, 3, 128, 128), "source" to longArrayOf(1, 512))),
        Triple("Restore", AI_FILES[2], mapOf("input" to longArrayOf(1, 3, 256, 256))),
        Triple("Beard remover", LAMA_FILE, mapOf("image" to longArrayOf(1, 3, 512, 512), "mask" to longArrayOf(1, 1, 512, 512))))
    for (threads in intArrayOf(AI_THREADS)) {
        val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(threads); setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT) }
        for ((name, file, ins) in models) {
            say("${out}Timing $name with $threads threads…")
            env.createSession(File(dir, file).path, opts).use { s ->
                val ms = (0 until 4).map { i -> val inputs = ins.mapValues { (_, sh) -> t(*sh) }
                    val t0 = System.nanoTime(); s.run(inputs).close(); inputs.values.forEach { it.close() }
                    (System.nanoTime() - t0) / 1_000_000 }.drop(1).sorted() // first run warms up
                out.append("$name ($threads thr): ${ms[1]} ms\n")
            }
        }
        opts.close()
    }
    // heat: the swap model non-stop for 2 minutes, first 40 s vs last 40 s
    OrtSession.SessionOptions().apply { setIntraOpNumThreads(AI_THREADS) }.use { opts -> env.createSession(File(dir, AI_FILES[1]).path, opts).use { s ->
        val start = System.nanoTime(); val times = ArrayList<Pair<Long, Long>>()
        while (System.nanoTime() - start < 120_000_000_000L) {
            val inputs = mapOf("target" to t(1, 3, 128, 128), "source" to t(1, 512)); val t0 = System.nanoTime(); s.run(inputs).close(); inputs.values.forEach { it.close() }
            times += (t0 - start) / 1_000_000_000 to (System.nanoTime() - t0) / 1_000_000
            say("${out}Heat test ${(System.nanoTime() - start) / 1_000_000_000}/120 s…")
        }
        fun avg(f: (Long) -> Boolean) = times.filter { f(it.first) }.map { it.second }.average().toLong()
        out.append("Heat: swap ${avg { it < 40 }} ms at start, ${avg { it >= 80 }} ms after 80 s\n")
    } }
    say("Speed test done — screenshot this and send it:\n$out")
}
