package com.example.facestudio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.*

// Faces in side views. MediaPipe loses a turned head; SCRFD still finds it, and 2DFAN4 gives 68 points that guess where
// the hidden eye is, so the swap stays clean on profiles. Both run on every frame, so the points never switch source.

val FIND_FILES = listOf("scrfd_2.5g.onnx", "2dfan4.onnx") // from huggingface.co/facefusion/models-3.0.0

class FaceFinder(dir: File, threads: Int) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(threads) }
    private val det = env.createSession(File(dir, FIND_FILES[0]).path, opts)
    private val fan = env.createSession(File(dir, FIND_FILES[1]).path, opts)

    /** Face boxes (x0, y0, x1, y1 in pixels) in an RGB frame, best first. */
    fun find(rgb: Mat, thr: Float = .5f): List<DoubleArray> {
        val size = 640; val r = min(size.toDouble() / rgb.rows(), size.toDouble() / rgb.cols())
        val small = Mat(); Imgproc.resize(rgb, small, Size(floor(rgb.cols() * r), floor(rgb.rows() * r)))
        val pad = Mat.zeros(size, size, CvType.CV_8UC3); val dst = pad.submat(0, small.rows(), 0, small.cols()); small.copyTo(dst)
        val input = OnnxTensor.createTensor(env, FloatBuffer.wrap(chw(pad, 1 / 128.0, -127.5 / 128)), longArrayOf(1, 3, size.toLong(), size.toLong()))
        val out = try { det.run(mapOf("input" to input)).use { res -> List(9) { i -> (res[i] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } } } } }
            finally { input.close(); listOf(small, pad, dst).forEach { it.release() } }
        val boxes = ArrayList<Pair<DoubleArray, Float>>()
        for ((i, st) in intArrayOf(8, 16, 32).withIndex()) {
            val sc = out[i]; val bb = out[i + 3]; val cols = size / st
            for (j in sc.indices) if (sc[j] >= thr) {
                val cell = j / 2; val ax = (cell % cols) * st.toDouble(); val ay = (cell / cols) * st.toDouble() // 2 anchors per cell
                boxes += doubleArrayOf((ax - bb[4 * j] * st) / r, (ay - bb[4 * j + 1] * st) / r, (ax + bb[4 * j + 2] * st) / r, (ay + bb[4 * j + 3] * st) / r) to sc[j]
            }
        }
        val kept = ArrayList<DoubleArray>() // non-maximum suppression, IoU 0.4
        for ((b, _) in boxes.sortedByDescending { it.second }) if (kept.none { iou(it, b) > .4 }) kept += b
        return kept
    }

    /** 68 points for the face in this box, or null when the model is unsure (score < 0.5). */
    fun landmarks(rgb: Mat, box: DoubleArray): List<Point>? {
        val s = 195 / max(box[2] - box[0], box[3] - box[1]); val tx = (256 - (box[0] + box[2]) * s) / 2; val ty = (256 - (box[1] + box[3]) * s) / 2
        val m = Mat(2, 3, CvType.CV_64F); m.put(0, 0, s, 0.0, tx, 0.0, s, ty)
        val c = Mat(); Imgproc.warpAffine(rgb, c, m, Size(256.0, 256.0)); Imgproc.cvtColor(c, c, Imgproc.COLOR_RGB2BGR) // the model takes BGR
        val lab = Mat(); Imgproc.cvtColor(c, lab, Imgproc.COLOR_BGR2Lab); val l = Mat(); Core.extractChannel(lab, l, 0)
        if (Core.mean(l).`val`[0] < 30) { // dark crop: lift contrast so the points are found
            Imgproc.createCLAHE(2.0).apply(l, l); Core.insertChannel(l, lab, 0); Imgproc.cvtColor(lab, c, Imgproc.COLOR_Lab2BGR)
        }
        val input = OnnxTensor.createTensor(env, FloatBuffer.wrap(chw(c, 1 / 255.0, 0.0)), longArrayOf(1, 3, 256, 256))
        val (lm, hm) = try { fan.run(mapOf("input" to input)).use { res -> List(2) { i -> (res[i] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } } } } }
            finally { input.close(); listOf(m, c, lab, l).forEach { it.release() } }
        var score = 0.0; for (k in 0 until 68) { var mx = Float.NEGATIVE_INFINITY; for (q in 0 until 4096) mx = max(mx, hm[k * 4096 + q]); score += mx }
        if (score / 68 < .5) return null
        return List(68) { k -> Point((lm[3 * k] / 64.0 * 256 - tx) / s, (lm[3 * k + 1] / 64.0 * 256 - ty) / s) }
    }

    override fun close() { det.close(); fan.close(); opts.close() }
}

private fun iou(a: DoubleArray, b: DoubleArray): Double {
    val w = min(a[2], b[2]) - max(a[0], b[0]); val h = min(a[3], b[3]) - max(a[1], b[1])
    if (w <= 0 || h <= 0) return 0.0
    val i = w * h; return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)
}

/** The 5 alignment points from 68: eye centres, nose tip, mouth corners. */
internal fun five68(p: List<Point>) = listOf(
    Point(p.slice(36..41).sumOf { it.x } / 6, p.slice(36..41).sumOf { it.y } / 6),
    Point(p.slice(42..47).sumOf { it.x } / 6, p.slice(42..47).sumOf { it.y } / 6), p[30], p[48], p[54])

/** Face outline from 68 points (jaw, brows lifted over the forehead, nose line), feathered, drawn in a w x h area at offset (ox, oy). */
internal fun outline68(p: List<Point>, w: Int, h: Int, ox: Int, oy: Int): Mat {
    val fh = hypot(p[8].x - p[27].x, p[8].y - p[27].y); val ux = (p[27].x - p[8].x) / max(fh, 1e-6); val uy = (p[27].y - p[8].y) / max(fh, 1e-6)
    val pts = p.slice(0..16) + p.slice(17..26).map { Point(it.x + ux * fh * .25, it.y + uy * fh * .25) } + p.slice(27..35)
    val mp = MatOfPoint(*pts.map { Point(it.x - ox, it.y - oy) }.toTypedArray()); val idx = MatOfInt(); Imgproc.convexHull(mp, idx)
    val hp = MatOfPoint(*idx.toArray().map { Point(pts[it].x - ox, pts[it].y - oy) }.toTypedArray())
    val m = Mat.zeros(h, w, CvType.CV_32F); Imgproc.fillConvexPoly(m, hp, Scalar(1.0))
    val k = max(3, (fh * .06).toInt()) or 1; val e = Mat.ones(k, k, CvType.CV_8UC1); Imgproc.erode(m, m, e)
    Imgproc.GaussianBlur(m, m, Size(0.0, 0.0), max(.5, fh * .05))
    listOf(mp, idx, hp, e).forEach { it.release() }
    return m
}
