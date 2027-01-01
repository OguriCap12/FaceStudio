package com.example.facestudio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.opencv.calib3d.Calib3d
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.sqrt

// AI face swap. ArcFace reads who the new person is; inswapper draws their face onto each frame's face, keeping that
// frame's light, expression and blur (what makes it look real); GFPGAN restores fine detail. OpenCV + ONNX Runtime only.

// full-precision swap (the fp16 one ran ~6 s a frame on the phone) and GPEN-256 restore (~6x faster than GFPGAN-512, near the same look)
val AI_FILES = listOf("arcface_w600k_r50.onnx", "inswapper_128.onnx", "gpen_bfr_256.onnx") // from huggingface.co/facefusion/models-3.0.0
private val ARC = doubleArrayOf(38.2946, 51.6963, 73.5318, 51.5014, 56.0252, 71.7366, 41.5493, 92.3655, 70.7299, 92.2041)
private val FFHQ = doubleArrayOf(192.98138, 239.94708, 318.90277, 240.1936, 256.63416, 314.01935, 201.26117, 371.41043, 313.08905, 371.15118)

/** The new person: who they are, as the swap model reads it. */
class SourceFace(val latent: FloatArray)

class AiSwap(dir: File, threads: Int) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val opts = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(threads); setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }
    private val arc = env.createSession(File(dir, AI_FILES[0]).path, opts)
    private val swp = env.createSession(File(dir, AI_FILES[1]).path, opts)
    private val gfp = env.createSession(File(dir, AI_FILES[2]).path, opts)
    // inswapper's identity projection (its unused 512x512 initializer), saved as little-endian float32
    private val emap = FloatArray(512 * 512).also { ByteBuffer.wrap(File(dir, "emap.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
    private val mask128 = softBox(128, .06); private val mask256 = softBox(256, .05)

    /** Reads who is in a photo (RGB) from its 468 points. */
    fun identity(rgb: Mat, pts: List<Point>): SourceFace {
        val (c, m) = align(rgb, five(pts), ARC, 1.0, 112)
        val e = infer(arc, mapOf("input" to tensor(chw(c, 1 / 127.5, -1.0), 3, 112)))
        c.release(); m.release()
        norm(e)
        val l = FloatArray(512); for (i in 0 until 512) { val ei = e[i]; if (ei != 0f) for (j in 0 until 512) l[j] += ei * emap[i * 512 + j] }
        return SourceFace(norm(l))
    }

    /** Puts the new person's face on this face (RGB frame, in place). k5: the 5 alignment points; p68: the 68 points,
     *  which trim the paste to the face outline (stops background bleeding past a turned face). fade 0..1 eases a face in and out. */
    fun swap(frame: Mat, k5: List<Point>, p68: List<Point>?, s: SourceFace, fade: Double = 1.0, restore: Double = .8) {
        val (c, m) = align(frame, k5, ARC, 128 / 112.0, 128)
        val out = infer(swp, mapOf("target" to tensor(chw(c, 1 / 255.0, 0.0), 3, 128),
            "source" to OnnxTensor.createTensor(env, FloatBuffer.wrap(s.latent), longArrayOf(1, 512))))
        val face = fromChw(out, 128, 255.0, 0.0); paste(frame, face, m, mask128, fade, p68)
        listOf(c, m, face).forEach { it.release() }
        if (restore <= 0) return
        val (c5, m5) = align(frame, k5, FFHQ, .5, 256) // restore detail on the swapped face
        val g = fromChw(infer(gfp, mapOf("input" to tensor(chw(c5, 2 / 255.0, -1.0), 3, 256))), 256, 127.5, 127.5)
        Core.addWeighted(c5, 1 - restore, g, restore, 0.0, g)
        paste(frame, g, m5, mask256, fade, p68)
        listOf(c5, m5, g).forEach { it.release() }
    }

    override fun close() { arc.close(); swp.close(); gfp.close(); opts.close(); mask128.release(); mask256.release() }

    private fun infer(s: OrtSession, inputs: Map<String, OnnxTensor>): FloatArray = try {
        s.run(inputs).use { r -> (r[0] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } } }
    } finally { inputs.values.forEach { it.close() } }

    private fun tensor(a: FloatArray, ch: Long, size: Long) = OnnxTensor.createTensor(env, FloatBuffer.wrap(a), longArrayOf(1, ch, size, size))
}

private fun norm(a: FloatArray): FloatArray { val n = sqrt(a.sumOf { it.toDouble() * it }).toFloat().coerceAtLeast(1e-9f); for (i in a.indices) a[i] /= n; return a }

/** MediaPipe's 468 points -> the 5 the models are aligned by: eyes (image left, right), nose tip, mouth corners. */
internal fun five(p: List<Point>) = listOf(Point((p[33].x + p[133].x) / 2, (p[33].y + p[133].y) / 2),
    Point((p[362].x + p[263].x) / 2, (p[362].y + p[263].y) / 2), p[1], p[61], p[291])

/** Crops the face upright to size x size, as the model was trained. Returns the crop and the frame -> crop transform. */
internal fun align(img: Mat, k5: List<Point>, tmpl: DoubleArray, scale: Double, size: Int): Pair<Mat, Mat> {
    val dst = MatOfPoint2f(*List(5) { Point(tmpl[2 * it] * scale, tmpl[2 * it + 1] * scale) }.toTypedArray())
    val src = MatOfPoint2f(*k5.toTypedArray()); val inl = Mat()
    val m = Calib3d.estimateAffinePartial2D(src, dst, inl, Calib3d.LMEDS)
    val c = Mat(); Imgproc.warpAffine(img, c, m, Size(size.toDouble(), size.toDouble()), Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE)
    listOf(dst, src, inl).forEach { it.release() }
    return c to m
}

private fun softBox(size: Int, blur: Double): Mat {
    val m = Mat.zeros(size, size, CvType.CV_32F); val b = (size * .08).toInt()
    m.submat(b, size - b, b, size - b).setTo(Scalar(1.0)); Imgproc.GaussianBlur(m, m, Size(0.0, 0.0), size * blur); return m
}

/** Warps a crop back into the frame (only the area it covers) and blends it in with its soft mask. */
internal fun paste(frame: Mat, face: Mat, m: Mat, mask: Mat, fade: Double, p68: List<Point>? = null) {
    val inv = Mat(); Imgproc.invertAffineTransform(m, inv)
    val s = face.cols().toDouble(); val a = DoubleArray(6) { inv.get(it / 3, it % 3)[0] }
    val xs = listOf(0.0, s, 0.0, s).zip(listOf(0.0, 0.0, s, s)) { x, y -> a[0] * x + a[1] * y + a[2] }
    val ys = listOf(0.0, s, 0.0, s).zip(listOf(0.0, 0.0, s, s)) { x, y -> a[3] * x + a[4] * y + a[5] }
    val r = clip(Rect(xs.min().toInt() - 1, ys.min().toInt() - 1, (xs.max() - xs.min()).toInt() + 3, (ys.max() - ys.min()).toInt() + 3), frame)
    if (r == null) { inv.release(); return }
    inv.put(0, 2, a[2] - r.x); inv.put(1, 2, a[5] - r.y)
    val f = Mat(); Imgproc.warpAffine(face, f, inv, r.size(), Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE)
    val w = Mat(); Imgproc.warpAffine(mask, w, inv, r.size(), Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0))
    if (p68 != null) outline68(p68, r.width, r.height, r.x, r.y).let { o -> Core.multiply(w, o, w); o.release() }
    if (fade < 1) Core.multiply(w, Scalar(fade), w)
    val roi = frame.submat(r); val rf = Mat(); roi.convertTo(rf, CvType.CV_32FC3); val ff = Mat(); f.convertTo(ff, CvType.CV_32FC3)
    val w3 = Mat(); Core.merge(listOf(w, w, w), w3)
    Core.subtract(ff, rf, ff); Core.multiply(ff, w3, ff); Core.add(rf, ff, rf); rf.convertTo(roi, frame.type())
    listOf(inv, f, w, roi, rf, ff, w3).forEach { it.release() }
}

/** RGB 8-bit image -> planar floats (x * scale + shift), as the models take them. */
internal fun chw(m: Mat, scale: Double, shift: Double): FloatArray {
    val f = Mat(); m.convertTo(f, CvType.CV_32FC3, scale, shift)
    val ch = ArrayList<Mat>(); Core.split(f, ch)
    val n = m.rows() * m.cols(); val out = FloatArray(3 * n); val tmp = FloatArray(n)
    for (c in 0..2) { ch[c].get(0, 0, tmp); System.arraycopy(tmp, 0, out, c * n, n) }
    (ch + f).forEach { it.release() }
    return out
}

/** Planar floats -> RGB 8-bit image (x * scale + shift, clamped). */
internal fun fromChw(a: FloatArray, size: Int, scale: Double, shift: Double): Mat {
    val n = size * size
    val ch = List(3) { c -> Mat(size, size, CvType.CV_32F).also { it.put(0, 0, a.copyOfRange(c * n, (c + 1) * n)) } }
    val f = Mat(); Core.merge(ch, f); val o = Mat(); f.convertTo(o, CvType.CV_8UC3, scale, shift)
    (ch + f).forEach { it.release() }
    return o
}
