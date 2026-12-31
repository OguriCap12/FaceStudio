package com.example.facestudio

import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import kotlin.math.*

// Pixel work for one face in one frame, and the cleanup of face paths over time.
// OpenCV and plain Kotlin only (no Android), so it can be tested off the phone.

/** Inner lip line: the mouth opening, where the person's own teeth and tongue stay visible. */
internal val MOUTH = intArrayOf(78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191)
private val MOUTH_SET = MOUTH.toSet()
private val LIPS = (MOUTH + intArrayOf(61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)).toSet()
// Brows, eyes, nose and lips: always the new face here (glasses and dark eyes must not punch holes in it).
private val CORE = intArrayOf(70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 205, 425, 4)
private val SKIN = intArrayOf(50, 280, 151) // cheeks and forehead: skin colour is read here, not from eyes, brows or beard
internal const val NOSE_TIP = 1

internal fun area(a: Point, b: Point, c: Point) = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)
private fun ellipse(r: Int) = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(2.0 * r + 1, 2.0 * r + 1))

private fun bounds(p: List<Point>) = MatOfPoint(*p.toTypedArray()).let { m -> Imgproc.boundingRect(m).also { m.release() } }

internal fun clip(r: Rect, m: Mat): Rect? {
    val x1 = max(r.x, 0); val y1 = max(r.y, 0)
    val x2 = min(r.x + r.width + 1, m.cols()); val y2 = min(r.y + r.height + 1, m.rows())
    return if (x2 > x1 && y2 > y1) Rect(x1, y1, x2 - x1, y2 - y1) else null
}

/** A replacement face: its picture, landmarks and mesh (triangles ordered far parts first, nose last). */
class SourceFace(val img: Mat, /* RGB, or RGBA with alpha = real face skin */ val pts: List<Point>, val tris: List<IntArray>, val hair: DoubleArray?) {
    private val h = pts.maxOf { it.y } - pts.minOf { it.y }
    private val pyr = mutableListOf(img to pts)

    /** The smallest half-size copy still as tall as the face it covers: shrinking a big photo 3-5x in one warp shimmers on a moving face. */
    fun near(targetH: Double): Pair<Mat, List<Point>> {
        while (h / (1 shl pyr.size) >= targetH && pyr.last().first.cols() > 64) {
            val (m, p) = pyr.last(); val d = Mat(); Imgproc.pyrDown(m, d)
            pyr += d to p.map { Point(it.x / 2, it.y / 2) }
        }
        return pyr.lastOrNull { (_, p) -> p.maxOf { it.y } - p.minOf { it.y } >= targetH } ?: pyr[0]
    }

    fun release() = pyr.forEach { it.first.release() }
}

/** Colour settings carried from frame to frame for one person, so the new face does not pump brighter and darker. */
class Look { var color: DoubleArray? = null; var hair: DoubleArray? = null }

/**
 * Warps the new face only where it really lands (no folded triangles, mouth left open), keeps the person's own hair
 * and background in front, matches colour and shading, smears it like the frame when the head moves, feathers the edge.
 * motion: how far the face moves per frame, in pixels. fade: 0..1 while a face appears or is lost.
 */
internal fun swapFace(frame: Mat, s: SourceFace, dst: List<Point>, seg: Mat?, look: Look, motion: Point? = null, fade: Double = 1.0) {
    val box = bounds(dst)
    val fw = max(box.width, box.height)
    val pad = (fw * 0.15).toInt() + 2
    val r = clip(Rect(box.x - pad, box.y - pad, box.width + 2 * pad, box.height + 2 * pad), frame) ?: return
    if (r.width < 8 || r.height < 8) return
    val d = dst.map { Point(it.x - r.x, it.y - r.y) }
    val (simg, spts) = s.near(box.height.toDouble())
    val w4 = Mat.zeros(r.height, r.width, CvType.CV_8UC(simg.channels()))
    val mask = Mat.zeros(r.height, r.width, CvType.CV_8UC1)
    for (t in s.tris) {
        if (t.all { it in MOUTH_SET }) continue
        val sp = t.map { spts[it] }; val dp = t.map { d[it] }
        val a = area(dp[0], dp[1], dp[2])
        if (abs(a) < 0.5 || a * area(sp[0], sp[1], sp[2]) < 0) continue // folded on a turned head
        warpTri(simg, w4, mask, sp, dp)
    }
    val warped: Mat
    if (simg.channels() == 4) { // drop the new photo's own hair and background, or its fringe is pasted on the forehead
        val ch = ArrayList<Mat>(); Core.split(w4, ch); warped = Mat(); Core.merge(ch.subList(0, 3), warped)
        Imgproc.threshold(ch[3], ch[3], 127.0, 255.0, Imgproc.THRESH_BINARY); Core.bitwise_and(mask, ch[3], mask)
        ch.forEach { it.release() }; w4.release()
    } else warped = w4
    if (Core.countNonZero(mask) < 50) { warped.release(); mask.release(); return }
    val roi = frame.submat(r)
    // Only face and body skin is replaced (own hair, hands, background stay in front). How much the segmenter is
    // trusted eases in with how much skin it finds: a hard on/off switch made the face pop between frames.
    var keep: Mat? = null; var trust = 0.0; var own = mask
    if (seg != null) {
        val sr = seg.submat(r); val k8 = Mat(); Core.inRange(sr, Scalar(2.0), Scalar(3.0), k8)
        val core = MatOfInt(); val cp = MatOfPoint(*CORE.map { d[it] }.toTypedArray()); Imgproc.convexHull(cp, core)
        val hull = MatOfPoint(*core.toArray().map { d[CORE[it]] }.toTypedArray())
        Imgproc.fillConvexPoly(k8, hull, Scalar(255.0)); listOf(core, cp, hull).forEach { it.release() }
        val both = Mat(); Core.bitwise_and(mask, k8, both)
        trust = ((Core.countNonZero(both).toDouble() / Core.countNonZero(mask) - 0.4) / 0.3).coerceIn(0.0, 1.0)
        if (trust > 0) { // soft edge: the segmenter works at 256 px, its hard steps crawl on a moving face
            keep = Mat(); k8.convertTo(keep, CvType.CV_32F, 1 / 255.0)
            Imgproc.GaussianBlur(keep, keep, Size(0.0, 0.0), max(1.0, frame.cols() / 256.0), max(1.0, frame.rows() / 256.0))
        }
        if (trust >= 0.5) own = both else both.release()
        sr.release(); k8.release()
    }
    val spots = Mat.zeros(r.height, r.width, CvType.CV_8UC1)
    for (i in SKIN) Imgproc.circle(spots, d[i], max(2, (fw * .08).toInt()), Scalar(255.0), -1)
    Core.bitwise_and(spots, own, spots)
    matchColor(warped, roi, spots, look)
    relight(warped, roi, own, fw)
    val blur = motion?.let { motionKernel(it) }
    if (blur != null) { // the frame is smeared along the motion; a sharp pasted face looks like a sticker
        val out = Mat(); Core.bitwise_not(mask, out); roi.copyTo(warped, out); out.release() // smear into the real picture, not black
        Imgproc.filter2D(warped, warped, -1, blur)
    }
    val k = (fw * 0.03).toInt().coerceAtLeast(2)
    ellipse(2 * k).let { e -> Imgproc.erode(mask, mask, e); e.release() }
    val mouth = MatOfPoint(*MOUTH.map { d[it] }.toTypedArray())
    Imgproc.fillPoly(mask, listOf(mouth), Scalar(0.0)) // after the erode, or the hole grows and the real lips show twice
    val alpha = Mat(); mask.convertTo(alpha, CvType.CV_32F, fade / 255.0)
    Imgproc.GaussianBlur(alpha, alpha, Size(4.0 * k + 1, 4.0 * k + 1), 0.0)
    keep?.let { it.convertTo(it, -1, trust, 1 - trust); Core.multiply(alpha, it, alpha) }
    blur?.let { Imgproc.filter2D(alpha, alpha, -1, it) }
    val a3 = Mat(); Core.merge(listOf(alpha, alpha, alpha), a3)
    val wf = Mat(); warped.convertTo(wf, CvType.CV_32FC3); val rf = Mat(); roi.convertTo(rf, CvType.CV_32FC3)
    Core.subtract(wf, rf, wf); Core.multiply(wf, a3, wf); Core.add(rf, wf, rf); rf.convertTo(roi, frame.type())
    if (own !== mask) own.release()
    listOfNotNull(warped, mask, spots, mouth, roi, alpha, a3, wf, rf, keep, blur).forEach { it.release() }
}

/** A line along the motion, half as long as one frame's travel (a typical shutter), or null when the face is still. */
private fun motionKernel(v: Point): Mat? {
    val dist = hypot(v.x, v.y); val len = min(0.5 * dist, 25.0)
    if (len < 1.5) return null
    val n = ceil(len).toInt() or 1
    val c = (n - 1) / 2.0; val ux = v.x / dist * len / 2; val uy = v.y / dist * len / 2
    val k8 = Mat.zeros(n, n, CvType.CV_8UC1)
    Imgproc.line(k8, Point((c - ux) * 16, (c - uy) * 16), Point((c + ux) * 16, (c + uy) * 16), Scalar(255.0), 1, Imgproc.LINE_AA, 4)
    val k = Mat(); k8.convertTo(k, CvType.CV_32F); k8.release()
    val sum = Core.sumElems(k).`val`[0]
    if (sum < 1) { k.release(); return null }
    Core.divide(k, Scalar(sum), k)
    return k
}

/** Moves the person's broad light (direction, shadows, coloured side light) onto the new face: ratio of heavily blurred images.
 *  The blur is wide so the real eyes, brows and beard are not printed onto the new face when the two do not line up. */
private fun relight(src: Mat, dst: Mat, mask: Mat, fw: Int) {
    val small = Size(max(1, src.cols() / 4).toDouble(), max(1, src.rows() / 4).toDouble()) // shading is smooth: work at 1/4 size
    val m = Mat(); mask.convertTo(m, CvType.CV_32F, 1 / 255.0)
    val m3 = Mat(); Core.merge(listOf(m, m, m), m3)
    fun low(x: Mat): Mat {
        val f = Mat(); x.convertTo(f, CvType.CV_32FC3); Core.multiply(f, m3, f)
        val q = Mat(); Imgproc.resize(f, q, small, 0.0, 0.0, Imgproc.INTER_AREA)
        Imgproc.GaussianBlur(q, q, Size(0.0, 0.0), max(1.0, fw / 40.0)) // fw/10 at full size
        Core.add(q, Scalar.all(1.0), q); f.release(); return q
    }
    val ls = low(src); val ld = low(dst); val gain = Mat(); Core.divide(ld, ls, gain)
    Core.min(gain, Scalar.all(1.4), gain); Core.max(gain, Scalar.all(0.7), gain)
    val g3 = Mat(); Imgproc.resize(gain, g3, src.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
    val sf = Mat(); src.convertTo(sf, CvType.CV_32FC3); Core.multiply(sf, g3, sf); sf.convertTo(src, src.type())
    listOf(m, m3, ls, ld, gain, g3, sf).forEach { it.release() }
}

/** Gives the new face the skin tone and contrast of the face it covers (Lab mean and spread on cheeks and forehead),
 *  eased over a few frames so it does not pump as the head moves. */
private fun matchColor(src: Mat, dst: Mat, spots: Mat, look: Look) {
    val a = Mat(); Imgproc.cvtColor(src, a, Imgproc.COLOR_RGB2Lab)
    if (Core.countNonZero(spots) >= 50) {
        val b = Mat(); Imgproc.cvtColor(dst, b, Imgproc.COLOR_RGB2Lab)
        val ma = MatOfDouble(); val sa = MatOfDouble(); val mb = MatOfDouble(); val sb = MatOfDouble()
        Core.meanStdDev(a, ma, sa, spots); Core.meanStdDev(b, mb, sb, spots)
        val m1 = ma.toArray(); val s1 = sa.toArray(); val m2 = mb.toArray(); val s2 = sb.toArray()
        val now = DoubleArray(6) { i -> val c = i % 3
            val g = (s2[c] / max(s1[c], 1.0)).coerceIn(0.9, 1.1)
            if (i < 3) g else m2[c] - g * m1[c] }
        look.color = look.color?.let { o -> DoubleArray(6) { o[it] + 0.2 * (now[it] - o[it]) } } ?: now
        listOf(b, ma, sa, mb, sb).forEach { it.release() }
    }
    val p = look.color ?: run { a.release(); return }
    val ch = ArrayList<Mat>(); Core.split(a, ch)
    for (c in 0..2) ch[c].convertTo(ch[c], -1, p[c], p[c + 3])
    Core.merge(ch, a); Imgproc.cvtColor(a, src, Imgproc.COLOR_Lab2RGB)
    (listOf(a) + ch).forEach { it.release() }
}

private fun warpTri(src: Mat, dst: Mat, cover: Mat, s: List<Point>, d: List<Point>) {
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

/** Shifts the colour of the hair around this face towards the new face's hair; keeps its strands and shading. */
internal fun recolorHair(frame: Mat, segMask: Mat, face: List<Point>, target: DoubleArray, look: Look, fade: Double = 1.0) {
    val b = bounds(face)
    val r = clip(Rect(b.x - (b.width * .6).toInt(), b.y - (b.height * .9).toInt(),
        (b.width * 2.2).toInt(), (b.height * 2.0).toInt()), frame) ?: return
    val sr = segMask.submat(r); val m = Mat(); Core.compare(sr, Scalar(1.0), m, Core.CMP_EQ); sr.release()
    if (Core.countNonZero(m) < 200) { m.release(); return }
    val roi = frame.submat(r)
    val lab = Mat(); Imgproc.cvtColor(roi, lab, Imgproc.COLOR_RGB2Lab)
    val mean = Core.mean(lab, m)
    val now = DoubleArray(3) { c -> ((target[c] - mean.`val`[c]) * if (c == 0) .8 else .6).coerceIn(-25.0, 25.0) }
    val shift = look.hair?.let { o -> DoubleArray(3) { o[it] + 0.2 * (now[it] - o[it]) } } ?: now // eased: no colour pumping
    look.hair = shift
    val ch = ArrayList<Mat>(); Core.split(lab, ch)
    for (c in 0..2) ch[c].convertTo(ch[c], -1, 1.0, shift[c] * fade)
    Core.merge(ch, lab)
    val rec = Mat(); Imgproc.cvtColor(lab, rec, Imgproc.COLOR_Lab2RGB)
    // soft edge so the hair line does not look cut out
    val a = Mat(); m.convertTo(a, CvType.CV_32F, 1 / 255.0); Imgproc.GaussianBlur(a, a, Size(9.0, 9.0), 0.0)
    val a3 = Mat(); Core.merge(listOf(a, a, a), a3)
    val rf = Mat(); rec.convertTo(rf, CvType.CV_32FC3); val of = Mat(); roi.convertTo(of, CvType.CV_32FC3)
    Core.subtract(rf, of, rf); Core.multiply(rf, a3, rf); Core.add(of, rf, of); of.convertTo(roi, frame.type())
    (listOf(m, roi, lab, rec, a, a3, rf, of) + ch).forEach { it.release() }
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

/** How far the face moves per frame (centre of its landmarks, from the frames either side), scaled to output pixels. */
internal fun motionAt(a: Array<FloatArray?>, i: Int, sx: Double, sy: Double): Point? {
    val p = a.getOrNull(i - 1); val q = a.getOrNull(i + 1)
    val steps = (if (p != null) 1 else 0) + (if (q != null) 1 else 0)
    if (steps == 0) return null
    val from = p ?: a[i] ?: return null; val to = q ?: a[i] ?: return null
    fun cx(f: FloatArray) = (f.indices step 2).sumOf { f[it].toDouble() } / (f.size / 2)
    fun cy(f: FloatArray) = (1 until f.size step 2).sumOf { f[it].toDouble() } / (f.size / 2)
    return Point((cx(to) - cx(from)) / steps * sx, (cy(to) - cy(from)) / steps * sy)
}
