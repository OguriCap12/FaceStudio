// Edit-only port of Flux2KleinGenerator from google-ai-edge litert-samples (Apache-2.0).
// FLUX.2 [klein] 4B (Apache-2.0): 4 steps, no CFG, int8 graphs on the LiteRT CPU, one graph resident at a time.
package com.example.facestudio

import android.content.Context
import android.graphics.Bitmap
import com.google.ai.edge.litert.Environment
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

private const val FLUX_HF = "https://huggingface.co/litert-community/FLUX.2-klein-4B-LiteRT/resolve/main/"
private val FLUX_FILES = listOf("kv_vae_enc.tflite", "kv_vae.tflite", "kce_prep.tflite", "kce_final.tflite",
    "ke_enc0.tflite", "ke_enc1.tflite", "ke_enc2.tflite", "kce_double0.tflite", "kce_double1.tflite",
    "kce_single0.tflite", "kce_single1.tflite", "kce_single2.tflite", "kce_single3.tflite",
    "qwen_embed_fp16.bin", "qwen_vocab.txt", "qwen_merges.txt", "qwen_special.txt")
private val BINS = listOf("enc_cos", "enc_sin", "cos", "sin", "temb", "dsigma", "latents0", "bn_mean", "bn_std",
    "unpack_perm", "unpatch_perm", "patch_perm")
private const val STEPS = 4; private const val TEXT = 512; private const val DIM = 2560
private const val CH = 128; private const val SIDE = 16; private const val SIZE = 256

/** Downloads the editing graphs (about 7.5 GB) the first time; the fixed inputs ship in the app. */
fun ensureFlux(ctx: Context, onProgress: (Float) -> Unit): File {
    val dir = File(ctx.filesDir, "flux").apply { mkdirs() }
    BINS.forEach { n -> File(dir, "$n.bin").let { f -> if (!f.exists()) ctx.assets.open("flux/$n.bin").use { i -> f.outputStream().use { i.copyTo(it) } } } }
    val todo = FLUX_FILES.filter { !File(dir, it).exists() }
    if (todo.isNotEmpty() && dir.usableSpace < 8_500_000_000L)
        error("Photo editing needs about 8 GB free storage. Free up space and try again.")
    download(dir, todo.associateWith { FLUX_HF + (if (it.startsWith("qwen")) "tokenizer/" else "") + it }, onProgress)
    return dir
}

/** Edits [photo] (center-squared to 256 px) as [prompt] says. Minutes on a phone CPU. */
fun fluxEdit(dir: File, photo: Bitmap, prompt: String, log: StringBuilder, onStatus: (String) -> Unit): Bitmap {
    fun f(n: String) = ByteBuffer.wrap(File(dir, "$n.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().let { b -> FloatArray(b.remaining()).also { b.get(it) } }
    fun i(n: String) = ByteBuffer.wrap(File(dir, "$n.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().let { b -> IntArray(b.remaining()).also { b.get(it) } }
    val t0 = System.currentTimeMillis()
    fun sec() = (System.currentTimeMillis() - t0) / 1000
    val env = Environment.create()
    try {
        fun run(name: String, vararg x: FloatArray) = ChunkRunner.gpu(env, name, dir, x.toList()).also { o ->
            // Per-graph numbers, saved next to the result, to compare the phone against the host run.
            o.forEachIndexed { k, a -> var lo = Float.MAX_VALUE; var hi = -Float.MAX_VALUE; var sum = 0.0; var bad = 0
                for (v in a) { if (v.isNaN() || v.isInfinite()) bad++ else { if (v < lo) lo = v; if (v > hi) hi = v; sum += v } }
                log.append("$name[$k] n=${a.size} min=$lo max=$hi mean=${sum / a.size} bad=$bad t=${sec()}s\n") } }
        val bnMean = f("bn_mean"); val bnStd = f("bn_std"); val plane = SIDE * SIDE
        val (emb, mask) = PromptEncoder(dir).use { e -> val t = e.tokenize(prompt); log.append("prompt=\"$prompt\" tokens=${t.realCount}\n"); e.embed(t) to e.attentionMask(t) }

        onStatus("Reading your photo…")
        val lat = run("kv_vae_enc.tflite", planar(photo))[0]
        val perm = i("patch_perm"); val packed = FloatArray(perm.size) { lat[perm[it]] }
        val ref = FloatArray(plane * CH)
        for (c in 0 until CH) for (p in 0 until plane) ref[p * CH + c] = (packed[c * plane + p] - bnMean[c]) / bnStd[c]

        val ec = f("enc_cos"); val es = f("enc_sin"); val taps = ArrayList<FloatArray>(3); var h = emb
        for (k in 0 until 3) { onStatus("Reading your prompt ${k + 1}/3… (${sec()} s)"); h = run("ke_enc$k.tflite", h, mask, ec, es)[0]; taps.add(h) }
        val text = FloatArray(TEXT * 3 * DIM)
        for (t in 0 until TEXT) for (k in 0 until 3) System.arraycopy(taps[k], t * DIM, text, (t * 3 + k) * DIM, DIM)
        taps.clear()

        val cos = f("cos"); val sin = f("sin"); val temb = f("temb"); val ds = f("dsigma")
        val latents = f("latents0").also { n -> val r = java.util.Random(); for (q in n.indices) n[q] = r.nextGaussian().toFloat() } // new seed each edit
        val tw = temb.size / STEPS
        for (s in 0 until STEPS) {
            val te = temb.copyOfRange(s * tw, (s + 1) * tw)
            val prep = run("kce_prep.tflite", latents + ref, text, te)
            var img = prep[0]; var txt = prep[1]
            for (k in 0 until 2) { val o = run("kce_double$k.tflite", img, txt, cos, sin, prep[2], prep[3]); img = o[0]; txt = o[1] }
            var joint = txt + img
            for (k in 0 until 4) { onStatus("Painting: step ${s + 1}/$STEPS, part ${k + 1}/4… (${sec()} s)"); joint = run("kce_single$k.tflite", joint, cos, sin, prep[4])[0] }
            val pred = run("kce_final.tflite", joint, te)[0]
            for (q in latents.indices) latents[q] += ds[s] * pred[q] // only the noise half moves
        }

        onStatus("Finishing… (${sec()} s)")
        val up = i("unpack_perm"); val un = FloatArray(up.size) { latents[up[it]] }
        for (c in 0 until CH) for (p in 0 until plane) un[c * plane + p] = un[c * plane + p] * bnStd[c] + bnMean[c]
        val ip = i("unpatch_perm")
        return toBitmap(run("kv_vae.tflite", FloatArray(ip.size) { un[ip[it]] })[0])
    } finally { env.close() }
}

private fun planar(src: Bitmap): FloatArray {
    val side = minOf(src.width, src.height)
    val sq = Bitmap.createBitmap(src, (src.width - side) / 2, (src.height - side) / 2, side, side)
    val px = IntArray(SIZE * SIZE); Bitmap.createScaledBitmap(sq, SIZE, SIZE, true).getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
    val n = px.size; val out = FloatArray(3 * n)
    for (q in 0 until n) { val c = px[q]
        out[q] = (c shr 16 and 255) / 127.5f - 1f; out[n + q] = (c shr 8 and 255) / 127.5f - 1f; out[2 * n + q] = (c and 255) / 127.5f - 1f }
    return out
}

private fun toBitmap(img: FloatArray): Bitmap {
    val n = SIZE * SIZE
    fun b(v: Float) = ((v.coerceIn(-1f, 1f) + 1f) * 127.5f).toInt()
    val px = IntArray(n) { q -> (255 shl 24) or (b(img[q]) shl 16) or (b(img[n + q]) shl 8) or b(img[2 * n + q]) }
    return Bitmap.createBitmap(px, SIZE, SIZE, Bitmap.Config.ARGB_8888)
}
