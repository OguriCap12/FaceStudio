package com.example.facestudio

import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import kotlin.math.*

// Pixel work for one face in one frame, and the cleanup of face paths over time.
// OpenCV and plain Kotlin only (no Android), so it can be tested off the phone.

/** Inner lip line: the mouth opening, where the person's own teeth and tongue stay visible. */
internal val MOUTH = intArrayOf(78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191)
private val LIPS = (MOUTH + intArrayOf(61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)).toSet()
internal const val NOSE_TIP = 1

internal fun area(a: Point, b: Point, c: Point) = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)
internal fun bounds(p: List<Point>) = MatOfPoint(*p.toTypedArray()).let { m -> Imgproc.boundingRect(m).also { m.release() } }

internal fun clip(r: Rect, m: Mat): Rect? {
    val x1 = max(r.x, 0); val y1 = max(r.y, 0)
    val x2 = min(r.x + r.width + 1, m.cols()); val y2 = min(r.y + r.height + 1, m.rows())
    return if (x2 > x1 && y2 > y1) Rect(x1, y1, x2 - x1, y2 - y1) else null
}

/** Colour settings carried from frame to frame for one person, so the new head does not pump brighter and darker. */
class Look { var color: DoubleArray? = null; var beard: Boolean? = null; var beardPrev: Mat? = null; var beardFrame = 0 }

internal fun warpTri(src: Mat, dst: Mat, cover: Mat, s: List<Point>, d: List<Point>) {
    val r1 = clip(bounds(s), src) ?: return
    val r2 = clip(bounds(d), dst) ?: return
    val s1 = MatOfPoint2f(*s.map { Point(it.x - r1.x, it.y - r1.y) }.toTypedArray())
    val dRel = d.map { Point(it.x - r2.x, it.y - r2.y) }
    val m = Imgproc.getAffineTransform(s1, MatOfPoint2f(*dRel.toTypedArray()))
    val sub = src.submat(r1); val patch = Mat()
    Imgproc.warpAffine(sub, patch, m, r2.size(), Imgproc.INTER_LINEAR, Core.BORDER_REFLECT_101)
    val mask = Mat.zeros(r2.height, r2.width, CvType.CV_8UC1)
    MatOfPoint(*dRel.toTypedArray()).let { p -> Imgproc.fillConvexPoly(mask, p, Scalar(255.0)); p.release() }
    val dr = dst.submat(r2); patch.copyTo(dr, mask)
    val cr = cover.submat(r2); Core.bitwise_or(cr, mask, cr)
    listOf(sub, patch, mask, m, s1, dr, cr).forEach { it.release() }
}

/**
 * One person's landmark path over the video (null where not found). Fills gaps of up to [gap] frames, drops
 * one- or two-frame mistakes (a chest or a hand taken for a face), then smooths with past and future frames.
 */
internal fun clean(src: Array<FloatArray?>, gap: Int): Array<FloatArray?> {
    val n = src.size; val a = src.copyOf()
    // Fill gaps first: a fast-moving face is found in 2 of 3 frames, and those short runs must join up, not be thrown away.
    var i = 0
    while (i < n) {
        if (a[i] != null) { i++; continue }
        var j = i; while (j < n && a[j] == null) j++
        if (i > 0 && j < n && j - i <= gap) {
            val p = a[i - 1]!!; val q = a[j]!!
            for (x in i until j) { val u = (x - i + 1f) / (j - i + 1); a[x] = FloatArray(p.size) { p[it] + (q[it] - p[it]) * u } }
        }
        i = j
    }
    i = 0
    while (i < n) { // then a face seen for under 3 frames in a row is a mistake
        if (a[i] == null) { i++; continue }
        var j = i; while (j < n && a[j] != null) j++
        if (j - i < 3 && n >= 3) for (x in i until j) a[x] = null
        i = j
    }
    // Savitzky-Golay: removes jitter but keeps speeding up, stopping and lip movement (a plain average slid and overshot).
    val sg = smooth(a, floatArrayOf(-3f, 12f, 17f, 12f, -3f))
    // Then a light [1,2,1] everywhere but the lips: SG alone lets frame-to-frame flicker through on still faces.
    val soft = smooth(sg, floatArrayOf(0f, 1f, 2f, 1f, 0f))
    for (x in 0 until n) { val o = soft[x] ?: continue; val s = sg[x]!!; for (t in o.indices) if (t / 2 in LIPS) o[t] = s[t] }
    return soft
}

private fun smooth(a: Array<FloatArray?>, wt: FloatArray) = Array(a.size) { x ->
    val c = a[x] ?: return@Array null
    val acc = FloatArray(c.size); var ws = 0f
    for (d in -2..2) { if (wt[d + 2] == 0f) continue; val q = a.getOrNull(x + d) ?: continue; val w = wt[d + 2]; for (t in acc.indices) acc[t] += q[t] * w; ws += w }
    for (t in acc.indices) acc[t] /= ws
    acc
}

/** 0..1: eases a face in and out over 5 frames where it appears or is lost (not at the clip's ends), instead of a hard cut. */
internal fun fadeAt(a: Array<FloatArray?>, i: Int): Double {
    for (k in 1..5) if ((i - k >= 0 && a[i - k] == null) || (i + k < a.size && a[i + k] == null)) return k / 6.0
    return 1.0
}
