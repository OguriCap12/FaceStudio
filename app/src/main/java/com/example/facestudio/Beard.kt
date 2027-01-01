package com.example.facestudio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.*

// Beard removal before the swap. The swap model keeps the person's own beard, and most of it sits on the jaw, outside
// the model's crop; so the beard area is repainted with LaMa (an inpainting AI) first, then the jaw gets a soft shadow.

private val OVAL = intArrayOf(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
private val LIPS = intArrayOf(61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)
private val CHEEK_LINE = intArrayOf(234, 137, 177, 147, 187, 207, 206, 203, 98, 97, 2, 326, 327, 423, 426, 427, 411, 376, 401, 366, 454)
// FFHQ points zoomed out (x0.72) and raised 40 px, so jaw and neck stubble fit in the 512 crop
private val WIDE = doubleArrayOf(192.98138, 239.94708, 318.90277, 240.1936, 256.63416, 314.01935, 201.26117, 371.41043, 313.08905, 371.15118)
    .mapIndexed { i, v -> (v - 256) * .72 + 256 - if (i % 2 == 1) 40 else 0 }.toDoubleArray()
const val LAMA_FILE = "lama_fp32.onnx" // huggingface.co/Carve/LaMa-ONNX, Apache-2.0

private fun fh(p: List<Point>) = hypot(p[152].x - p[10].x, p[152].y - p[10].y)

/** Lower face from ear to ear under the cheek line (chin points pushed down for neck stubble), and the lips. */
private fun zoneAndLips(p: List<Point>, h: Int, w: Int): Pair<Mat, Mat> {
    val f = fh(p); val c = p[1]
    val i0 = OVAL.indexOf(454); val i1 = OVAL.indexOf(234)
    val low = OVAL.slice(i0..i1).map { p[it] }.map { q ->
        val dx = q.x - c.x; val dy = q.y - c.y; val n = hypot(dx, dy) + 1e-6
        val push = f * .12 * ((dy / n - .6).coerceIn(0.0, 1.0) / .4)
        Point(q.x + dx / n * push, q.y + dy / n * push)
    }
    val zone = Mat.zeros(h, w, CvType.CV_8UC1); val lips = Mat.zeros(h, w, CvType.CV_8UC1)
    val zp = MatOfPoint(*(low + CHEEK_LINE.map { p[it] }).toTypedArray()); Imgproc.fillPoly(zone, listOf(zp), Scalar(255.0))
    val lp = MatOfPoint(*LIPS.map { p[it] }.toTypedArray()); Imgproc.fillPoly(lips, listOf(lp), Scalar(255.0))
    val r = max(1, (f * .01).toInt()); val k = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(2.0 * r + 1, 2.0 * r + 1))
    Imgproc.dilate(lips, lips, k); zone.setTo(Scalar(0.0), lips)
    listOf(zp, lp, k).forEach { it.release() }
    return zone to lips
}

/** True when the lower face is clearly darker than the upper cheeks: a beard or stubble worth removing. */
internal fun hasBeard(frame: Mat, p: List<Point>): Boolean {
    val b = clip(bounds(p), frame) ?: return false
    val sub = frame.submat(b); val q = p.map { Point(it.x - b.x, it.y - b.y) }
    val (zone, lips) = zoneAndLips(q, b.height, b.width)
    val cheeks = Mat.zeros(b.height, b.width, CvType.CV_8UC1)
    for (i in intArrayOf(50, 280)) Imgproc.circle(cheeks, q[i], max(2, (fh(q) * .05).toInt()), Scalar(255.0), -1)
    val g = Mat(); Imgproc.cvtColor(sub, g, Imgproc.COLOR_RGB2GRAY)
    val ok = Core.countNonZero(zone) > 100 && Core.mean(g, zone).`val`[0] < .85 * Core.mean(g, cheeks).`val`[0]
    listOf(sub, zone, lips, cheeks, g).forEach { it.release() }
    return ok
}

class Debeard(dir: File, threads: Int) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(threads); setCPUArenaAllocator(false) }
    private val lama = env.createSession(File(dir, LAMA_FILE).path, opts)

    /** Repaints the beard area of this face (RGB frame, in place). prev: last frame's result for this person, eased in. */
    fun apply(frame: Mat, p: List<Point>, look: Look) {
        look.beardFrame++
        val (c, m) = align(frame, five(p), WIDE, 1.0, 512)
        val a = DoubleArray(6) { m.get(it / 3, it % 3)[0] }
        val q = p.map { Point(a[0] * it.x + a[1] * it.y + a[2], a[3] * it.x + a[4] * it.y + a[5]) }
        val (zone, lips) = zoneAndLips(q, 512, 512)
        val k = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(13.0, 13.0)); Imgproc.dilate(zone, zone, k); zone.setTo(Scalar(0.0), lips)
        val reuse = look.beardPrev != null && look.beardFrame % 2 == 0 // every other frame: the face-aligned crop barely changes
        val out = if (reuse) look.beardPrev!!.clone() else lamaRun(c, zone)
        if (!reuse) look.beardPrev?.let { Core.addWeighted(out, .55, it, .45, 0.0, out); it.release() } // smooth over time
        if (!reuse) look.beardPrev = out.clone()
        val soft = Mat(); zone.convertTo(soft, CvType.CV_32F, 1 / 255.0); Imgproc.GaussianBlur(soft, soft, Size(0.0, 0.0), 4.0)
        val lf = Mat(); lips.convertTo(lf, CvType.CV_32F, -1 / 255.0, 1.0); Imgproc.GaussianBlur(lf, lf, Size(0.0, 0.0), 1.5); Core.multiply(soft, lf, soft)
        paste(frame, out, m, soft, 1.0)
        jawShadow(frame, p)
        listOf(c, m, zone, lips, k, out, soft, lf).forEach { it.release() }
    }

    private fun lamaRun(c: Mat, zone: Mat): Mat {
        val mask = FloatArray(512 * 512); val z = ByteArray(512 * 512); zone.get(0, 0, z); for (i in z.indices) if (z[i] != 0.toByte()) mask[i] = 1f
        val inputs = mapOf("image" to OnnxTensor.createTensor(env, FloatBuffer.wrap(chw(c, 1 / 255.0, 0.0)), longArrayOf(1, 3, 512, 512)),
            "mask" to OnnxTensor.createTensor(env, FloatBuffer.wrap(mask), longArrayOf(1, 1, 512, 512)))
        val raw = try { lama.run(inputs).use { r -> (r[0] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } } } }
            finally { inputs.values.forEach { it.close() } }
        val sc = if ((raw.maxOrNull() ?: 0f) <= 1.5f) 255.0 else 1.0
        return fromChw(raw, 512, sc, 0.0)
    }

    override fun close() { lama.close(); opts.close() }
}

/** Without the beard the jaw has no edge: a soft shadow just under the face outline brings it back. */
private fun jawShadow(frame: Mat, p: List<Point>) {
    val f = fh(p); val b = bounds(p)
    val r = clip(Rect(b.x - (f * .3).toInt(), b.y, b.width + (f * .6).toInt(), b.height + (f * .4).toInt()), frame) ?: return
    val q = p.map { Point(it.x - r.x, it.y - r.y) }
    val ov = Mat.zeros(r.height, r.width, CvType.CV_8UC1); val op = MatOfPoint(*OVAL.map { q[it] }.toTypedArray())
    Imgproc.fillPoly(ov, listOf(op), Scalar(255.0))
    val out = Mat(); Core.bitwise_not(ov, out); val d = Mat(); Imgproc.distanceTransform(out, d, Imgproc.DIST_L2, 5)
    val s = Mat(); Core.multiply(d, Scalar(-1 / (f * .06)), s); Core.exp(s, s); Core.multiply(s, Scalar(.38), s)
    val outF = Mat(); out.convertTo(outF, CvType.CV_32F, 1 / 255.0); Core.multiply(s, outF, s)
    val jawY = (q[132].y + q[361].y) / 2 // only under the jaw, not beside the cheeks
    for (y in 0 until r.height) { val v = ((y - jawY) / (f * .15)).coerceIn(0.0, 1.0); if (v < 1) Core.multiply(s.row(y), Scalar(v), s.row(y)) }
    Imgproc.GaussianBlur(s, s, Size(0.0, 0.0), max(.5, f * .008))
    val (zone, lips) = zoneAndLips(q, r.height, r.width)
    val zf = Mat(); zone.convertTo(zf, CvType.CV_32F, 1 / 255.0); Imgproc.GaussianBlur(zf, zf, Size(0.0, 0.0), max(.5, f * .02)); Core.multiply(s, zf, s)
    val roi = frame.submat(r); val rf = Mat(); roi.convertTo(rf, CvType.CV_32FC3)
    val keep = Mat(); s.convertTo(keep, -1, -1.0, 1.0); val k3 = Mat(); Core.merge(listOf(keep, keep, keep), k3)
    Core.multiply(rf, k3, rf); rf.convertTo(roi, frame.type())
    listOf(ov, op, out, d, s, outF, zone, lips, zf, roi, rf, keep, k3).forEach { it.release() }
}
