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
 * compares 4 and 8 CPU threads, runs the restore model for 3 minutes to see how much heat slows it, and reports memory.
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
        Triple("Restore", AI_FILES[2], mapOf("input" to longArrayOf(1, 3, 512, 512))),
        Triple("Beard remover", LAMA_FILE, mapOf("image" to longArrayOf(1, 3, 512, 512), "mask" to longArrayOf(1, 1, 512, 512))))
    for (threads in intArrayOf(4, 8)) {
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
    // heat: the restore model non-stop for 3 minutes, first minute vs last minute
    OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }.use { opts -> env.createSession(File(dir, AI_FILES[2]).path, opts).use { s ->
        val start = System.nanoTime(); val times = ArrayList<Pair<Long, Long>>()
        while (System.nanoTime() - start < 180_000_000_000L) {
            val inputs = mapOf("input" to t(1, 3, 512, 512)); val t0 = System.nanoTime(); s.run(inputs).close(); inputs.values.forEach { it.close() }
            times += (t0 - start) / 1_000_000_000 to (System.nanoTime() - t0) / 1_000_000
            say("${out}Heat test ${(System.nanoTime() - start) / 1_000_000_000}/180 s…")
        }
        fun avg(f: (Long) -> Boolean) = times.filter { f(it.first) }.map { it.second }.average().toLong()
        out.append("Heat: restore ${avg { it < 60 }} ms first minute, ${avg { it >= 120 }} ms last minute\n")
    } }
    say("Speed test done — screenshot this and send it:\n$out")
}
