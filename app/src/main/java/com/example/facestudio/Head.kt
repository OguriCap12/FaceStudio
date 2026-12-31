package com.example.facestudio

import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo
import kotlin.math.*

// Full-head swap. The new person's whole head (hair, ears, neck) moves rigidly with the person's head; their face
// follows the 468 points (expression, mouth, turning); the person's own hair and face are painted out around it.
// OpenCV only (no Android), so it can be tested off the phone.

private val OVAL = intArrayOf(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
private val SPOTS = intArrayOf(10, 151, 9, 50, 280, 101, 330, 117, 346, 4, 195) // forehead and cheeks: skin colour is read here

private fun dist(a: Point, b: Point) = hypot(a.x - b.x, a.y - b.y)
private fun f32(m: Mat, s: Double = 1 / 255.0) = Mat().also { m.convertTo(it, CvType.CV_32F, s) }
private fun x3(a: Mat) = Mat().also { Core.merge(listOf(a, a, a), it) }
private fun disc(r: Int) = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(2.0 * r + 1, 2.0 * r + 1))
private fun cls(seg: Mat, c: Int) = Mat().also { Core.compare(seg, Scalar(c.toDouble()), it, Core.CMP_EQ) }

/** a += (b - a) * w  (3-channel float images, w one channel). */
private fun mix(a: Mat, b: Mat, w: Mat) {
    val d = Mat(); Core.subtract(b, a, d); val w3 = x3(w); Core.multiply(d, w3, d); Core.add(a, d, a); d.release(); w3.release()
}

private fun ovalHull(p: List<Point>, h: Int, w: Int): Mat {
    val m = Mat.zeros(h, w, CvType.CV_8UC1); val idx = MatOfInt(); val op = MatOfPoint(*OVAL.map { p[it] }.toTypedArray())
    Imgproc.convexHull(op, idx); val hp = MatOfPoint(*idx.toArray().map { p[OVAL[it]] }.toTypedArray())
    Imgproc.fillConvexPoly(m, hp, Scalar(255.0)); listOf(idx, op, hp).forEach { it.release() }; return m
}

/**
 * The new person, from one photo: rig = photo + head matte, face = cleaned photo + face matte, aux = hair matte + face area.
 * Kept in half-size copies so a big photo is never shrunk 3-5x in one warp (that shimmers on a moving head).
 */
class SourceFace(rig: Mat, face: Mat, aux: Mat, val pts: List<Point>, val tris: List<IntArray>, val box: Rect) {
    class Level(val rig: Mat, val face: Mat, val aux: Mat, val pts: List<Point>, val scale: Double)
    private val fh = dist(pts[10], pts[152])
    private val pyr = mutableListOf(Level(rig, face, aux, pts, 1.0))

    /** The smallest copy whose face is still as tall as the face it lands on. */
    fun near(targetH: Double): Level {
        while (fh * pyr.last().scale / 2 >= targetH && pyr.last().rig.cols() > 64) {
            val l = pyr.last(); fun dn(m: Mat) = Mat().also { Imgproc.pyrDown(m, it) }
            pyr += Level(dn(l.rig), dn(l.face), dn(l.aux), l.pts.map { Point(it.x / 2, it.y / 2) }, l.scale / 2)
        }
        return pyr.lastOrNull { fh * it.scale >= targetH } ?: pyr[0]
    }

    fun release() = pyr.forEach { listOf(it.rig, it.face, it.aux).forEach(Mat::release) }
}

/** Builds the new person's head from their photo (RGB), its segmenter classes, 468 points and mesh. */
internal fun headSource(img: Mat, seg: Mat, pts: List<Point>, tris: List<IntArray>): SourceFace {
    val h = img.rows(); val w = img.cols(); val fh = dist(pts[10], pts[152]); val chin = pts[152]
    val eyeY = (pts[33].y + pts[263].y) / 2
    val trash = mutableListOf<Mat>()
    fun <T : Mat> t(m: T) = m.also { trash += it }
    val hull = t(ovalHull(pts, h, w)); val hair = t(cls(seg, 1)); val skin = t(cls(seg, 3)); val neck = t(cls(seg, 2))
    // neck only just under the chin, so the person's own beard and neck line are covered but not their chest
    val nb = t(Mat.zeros(h, w, CvType.CV_8UC1))
    Imgproc.rectangle(nb, Point(chin.x - .45 * fh, 0.0), Point(chin.x + .45 * fh, chin.y + .3 * fh), Scalar(255.0), -1)
    Core.bitwise_and(neck, nb, neck)
    val face = t(Mat()); Core.bitwise_or(hull, skin, face)
    val blob = t(Mat()); Core.bitwise_or(face, hair, blob); Core.bitwise_or(blob, neck, blob)
    val labels = t(Mat()); Imgproc.connectedComponents(blob, labels)
    val id = labels.get(pts[NOSE_TIP].y.toInt().coerceIn(0, h - 1), pts[NOSE_TIP].x.toInt().coerceIn(0, w - 1))[0]
    val keep = t(Mat()); if (id > 0) Core.compare(labels, Scalar(id), keep, Core.CMP_EQ) else blob.copyTo(keep) // one blob: the head
    val headA = t(f32(keep))
    // the neck fades out downwards
    val ramp = t(Mat(h, 1, CvType.CV_32F)); for (y in 0 until h) ramp.put(y, 0, ((chin.y + .3 * fh - y) / (.25 * fh)).coerceIn(0.0, 1.0))
    val fade = t(Mat()); Core.repeat(ramp, 1, w, fade)
    val notNeck = t(Mat()); Core.bitwise_or(face, hair, notNeck); fade.setTo(Scalar(1.0), notNeck)
    Core.multiply(headA, fade, headA)
    Imgproc.erode(headA, headA, t(Mat.ones(3, 3, CvType.CV_8UC1))); Imgproc.GaussianBlur(headA, headA, Size(0.0, 0.0), 2.0)
    // fade near the photo's own edges: hair cut off by the photo frame shows as straight lines otherwise
    val inner = t(Mat(h, w, CvType.CV_8UC1, Scalar(255.0)))
    Imgproc.rectangle(inner, Point(0.0, 0.0), Point(w - 1.0, h - 1.0), Scalar(0.0), 1)
    val dt = t(Mat()); Imgproc.distanceTransform(inner, dt, Imgproc.DIST_L2, 3)
    Core.multiply(dt, Scalar(1 / (.12 * fh)), dt); Core.min(dt, Scalar(1.0), dt); Core.multiply(headA, dt, headA)
    // face matte: the oval, minus the photo's hair above eye level
    val fa8 = t(Mat()); Imgproc.erode(hull, fa8, t(disc(max(1, (.01 * fh).toInt()))))
    val hairTop = t(hair.clone()); hairTop.rowRange(eyeY.toInt().coerceIn(0, h), h).setTo(Scalar(0.0)); fa8.setTo(Scalar(0.0), hairTop)
    val faceA = t(f32(fa8)); Imgproc.GaussianBlur(faceA, faceA, Size(0.0, 0.0), max(.5, .015 * fh))
    val isF = t(f32(hull)); Imgproc.GaussianBlur(isF, isF, Size(0.0, 0.0), 6.0)
    // paint out stray curls over the cheeks (below the eyes), or they warp into dark scratches on the face
    val core = t(Mat()); Imgproc.erode(hull, core, t(disc(max(1, (.05 * fh).toInt()))))
    val band = t(Mat()); Core.subtract(hull, core, band); band.rowRange(0, eyeY.toInt().coerceIn(0, h)).setTo(Scalar(0.0))
    val lab = t(Mat()); Imgproc.cvtColor(img, lab, Imgproc.COLOR_RGB2Lab); val l = t(Mat()); Core.extractChannel(lab, l, 0)
    val skinL = Core.mean(l, skin).`val`[0]
    val dark = t(Mat()); Imgproc.threshold(l, dark, skinL - 30, 255.0, Imgproc.THRESH_BINARY_INV); Core.bitwise_or(dark, hair, dark)
    Core.bitwise_and(band, dark, band); Imgproc.dilate(band, band, t(disc(2)))
    val cleaned = t(Mat()); Photo.inpaint(img, band, cleaned, 7.0, Photo.INPAINT_TELEA)
    fun pack(rgb: Mat, vararg a: Mat): Mat {
        val ch = ArrayList<Mat>(); if (rgb.channels() == 3) Core.split(rgb, ch) else ch += rgb
        a.forEach { ch += t(Mat()).also { o -> it.convertTo(o, CvType.CV_8U, 255.0) } }
        return Mat().also { Core.merge(ch, it); if (rgb.channels() == 3) ch.take(3).forEach(Mat::release) }
    }
    val rig = pack(img, headA); val faceImg = pack(cleaned, faceA)
    val aux = Mat(); Core.merge(listOf(t(Mat()).also { hair.copyTo(it) }, t(Mat()).also { isF.convertTo(it, CvType.CV_8U, 255.0) }), aux)
    val nz = t(Mat()); Imgproc.threshold(headA, nz, .01, 255.0, Imgproc.THRESH_BINARY); val nz8 = t(Mat()); nz.convertTo(nz8, CvType.CV_8U)
    val box = Imgproc.boundingRect(nz8)
    trash.forEach { it.release() }
    return SourceFace(rig, faceImg, aux, pts, tris, box)
}

/** 2x3 similarity, photo -> frame: the forehead-chin line gives size and tilt (it barely changes when the head turns,
 *  so the hair keeps its size), the nose bridge (168) gives position. */
internal fun headPose(s: List<Point>, d: List<Point>): DoubleArray {
    val v0x = s[152].x - s[10].x; val v0y = s[152].y - s[10].y; val v1x = d[152].x - d[10].x; val v1y = d[152].y - d[10].y
    val sc = hypot(v1x, v1y) / max(1e-6, hypot(v0x, v0y)); val a = atan2(v1y, v1x) - atan2(v0y, v0x)
    val c = sc * cos(a); val sn = sc * sin(a)
    return doubleArrayOf(c, -sn, d[168].x - (c * s[168].x - sn * s[168].y), sn, c, d[168].y - (sn * s[168].x + c * s[168].y))
}

/** Smooths head poses over +-5 frames (gaussian), harder than the points: the hair must not wobble. */
internal fun smoothPoses(a: Array<DoubleArray?>): Array<DoubleArray?> = Array(a.size) { i ->
    if (a[i] == null) return@Array null
    val acc = DoubleArray(6); var ws = 0.0
    for (d in -5..5) { val q = a.getOrNull(i + d) ?: continue; val w = exp(-.5 * (d / 2.5).pow(2)); for (k in 0..5) acc[k] += q[k] * w; ws += w }
    DoubleArray(6) { acc[it] / ws }
}

/** Puts the new person's whole head on this face. pose: from headPose (smoothed in video). fade: 0..1 as a face appears or is lost. */
internal fun swapHead(frame: Mat, s: SourceFace, dst: List<Point>, pose: DoubleArray, seg: Mat?, look: Look, fade: Double = 1.0) {
    val fh = dist(dst[10], dst[152]); if (fh < 8) return
    val lv = s.near(fh); val k = 1 / lv.scale
    fun tp(x: Double, y: Double) = Point(pose[0] * x + pose[1] * y + pose[2], pose[3] * x + pose[4] * y + pose[5])
    val b = s.box
    val corners = listOf(tp(b.x.toDouble(), b.y.toDouble()), tp(b.x + b.width.toDouble(), b.y.toDouble()),
        tp(b.x.toDouble(), b.y + b.height.toDouble()), tp(b.x + b.width.toDouble(), b.y + b.height.toDouble()))
    val fb = bounds(dst) // the person's own head reaches past the face: hair above and to the sides
    val own = listOf(Point(fb.x - .6 * fh, fb.y - 1.0 * fh), Point(fb.x + fb.width + .6 * fh, fb.y + fb.height + .3 * fh))
    val r = clip(bounds(corners + own), frame) ?: return
    if (r.width < 8 || r.height < 8) return
    val trash = mutableListOf<Mat>()
    fun <T : Mat> t(m: T) = m.also { trash += it }
    val sz = r.size()
    val m = t(Mat(2, 3, CvType.CV_64F)); m.put(0, 0, pose[0] * k, pose[1] * k, pose[2] - r.x, pose[3] * k, pose[4] * k, pose[5] - r.y)
    // layer 1: the whole head moved rigidly (never folds, never shakes)
    val rig4 = t(Mat()); Imgproc.warpAffine(lv.rig, rig4, m, sz, Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar.all(0.0))
    val aux2 = t(Mat()); Imgproc.warpAffine(lv.aux, aux2, m, sz, Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar.all(0.0))
    // layer 2: the face follows the points; folded or squashed-to-a-sliver triangles (turned head) are left to layer 1
    val d = dst.map { Point(it.x - r.x, it.y - r.y) }
    val face4 = t(Mat.zeros(r.height, r.width, CvType.CV_8UC4)); val cover = t(Mat.zeros(r.height, r.width, CvType.CV_8UC1))
    val ratio = s.tris.map { tr ->
        val aS = area(lv.pts[tr[0]], lv.pts[tr[1]], lv.pts[tr[2]])
        if (abs(aS) < .25) Double.NaN else area(d[tr[0]], d[tr[1]], d[tr[2]]) / aS
    }
    val med = ratio.filter { it > 0 }.sorted().let { if (it.isEmpty()) 0.0 else it[it.size / 2] }
    s.tris.forEachIndexed { i, tr -> if (med > 0 && ratio[i] >= .3 * med) warpTri(lv.face, face4, cover, tr.map { lv.pts[it] }, tr.map { d[it] }) }
    val rc = ArrayList<Mat>(); Core.split(rig4, rc); val fc = ArrayList<Mat>(); Core.split(face4, fc); val ac = ArrayList<Mat>(); Core.split(aux2, ac)
    trash += rc; trash += fc; trash += ac
    val head = t(Mat()); t(Mat()).also { Core.merge(rc.subList(0, 3), it) }.convertTo(head, CvType.CV_32FC3)
    val faceF = t(Mat()); t(Mat()).also { Core.merge(fc.subList(0, 3), it) }.convertTo(faceF, CvType.CV_32FC3)
    val fa = t(f32(fc[3])); val alpha = t(f32(rc[3])); val hairy = t(f32(ac[0])); val isf = t(f32(ac[1]))
    mix(head, faceF, fa); Core.max(alpha, fa, alpha); Core.add(isf, fa, isf); Core.min(isf, Scalar(1.0), isf)
    val roi = t(frame.submat(r))
    // colour: Lab mean/spread on forehead and cheek spots, eased over frames; the hair gets only the brightness and half the tint
    val fw = dist(dst[234], dst[454])
    val spots = t(Mat.zeros(r.height, r.width, CvType.CV_8UC1))
    for (i in SPOTS) Imgproc.circle(spots, d[i], max(2, (fw * .06).toInt()), Scalar(255.0), -1)
    if (seg != null) { val sk = t(Mat()); Core.inRange(t(seg.submat(r)), Scalar(2.0), Scalar(3.0), sk); Core.bitwise_and(spots, sk, spots) }
    val h8 = t(Mat()); head.convertTo(h8, CvType.CV_8UC3); val hl8 = t(Mat()); Imgproc.cvtColor(h8, hl8, Imgproc.COLOR_RGB2Lab)
    if (Core.countNonZero(spots) > 50) {
        val fl8 = t(Mat()); Imgproc.cvtColor(roi, fl8, Imgproc.COLOR_RGB2Lab)
        val ma = t(MatOfDouble()); val sa = t(MatOfDouble()); val mb = t(MatOfDouble()); val sb = t(MatOfDouble())
        Core.meanStdDev(hl8, ma, sa, spots); Core.meanStdDev(fl8, mb, sb, spots)
        val m1 = ma.toArray(); val s1 = sa.toArray(); val m2 = mb.toArray(); val s2 = sb.toArray()
        val g = DoubleArray(3) { (s2[it] / max(s1[it], 1.0)).coerceIn(.85, 1.15) }
        val now = DoubleArray(7) { if (it < 3) g[it] else if (it < 6) m2[it - 3] - g[it - 3] * m1[it - 3] else m2[0] / max(m1[0], 1.0) }
        look.color = look.color?.let { o -> DoubleArray(7) { o[it] + .2 * (now[it] - o[it]) } } ?: now
    }
    look.color?.let { p ->
        val hl = t(Mat()); hl8.convertTo(hl, CvType.CV_32FC3); val ch = ArrayList<Mat>(); Core.split(hl, ch); trash += ch
        for (c in 0..2) {
            val skinC = t(Mat()); ch[c].convertTo(skinC, -1, p[c], p[c + 3])
            val hairC = t(Mat()); if (c == 0) ch[0].convertTo(hairC, -1, p[6].coerceIn(.5, 1.3), 0.0)
                else Core.addWeighted(ch[c], .5, skinC, .5, 0.0, hairC)
            Core.subtract(hairC, skinC, hairC); Core.multiply(hairC, hairy, hairC); Core.add(skinC, hairC, ch[c])
        }
        Core.merge(ch, hl); hl.convertTo(hl8, CvType.CV_8UC3); Imgproc.cvtColor(hl8, h8, Imgproc.COLOR_Lab2RGB); h8.convertTo(head, CvType.CV_32FC3)
    }
    // relight the face part: the room's light direction and coloured side light land on the new face
    val fr = t(Mat()); roi.convertTo(fr, CvType.CV_32FC3)
    val lit = t(Mat()); Imgproc.threshold(isf, lit, .5, 1.0, Imgproc.THRESH_BINARY); val lit3 = t(x3(lit))
    val small = Size(max(1, r.width / 4).toDouble(), max(1, r.height / 4).toDouble())
    fun low(x: Mat): Mat { val q = t(Mat()); Core.multiply(x, lit3, q); val o = t(Mat()); Imgproc.resize(q, o, small, 0.0, 0.0, Imgproc.INTER_AREA)
        Imgproc.GaussianBlur(o, o, Size(0.0, 0.0), max(1.0, fw / 16)); Core.add(o, Scalar.all(1.0), o); return o }
    val gain = t(Mat()); Core.divide(low(fr), low(head), gain); Core.min(gain, Scalar.all(1.12), gain); Core.max(gain, Scalar.all(.8), gain)
    val gBig = t(Mat()); Imgproc.resize(gain, gBig, sz); Core.subtract(gBig, Scalar.all(1.0), gBig)
    Core.multiply(gBig, t(x3(isf)), gBig); Core.add(gBig, Scalar.all(1.0), gBig); Core.multiply(head, gBig, head)
    // paint out the person's own hair and face where the new head does not cover them
    val mine = t(ovalHull(d, r.height, r.width))
    if (seg != null) { val sr = t(seg.submat(r)); Core.bitwise_or(mine, t(cls(sr, 1)), mine); Core.bitwise_or(mine, t(cls(sr, 3)), mine) }
    Imgproc.dilate(mine, mine, t(disc(4)))
    val open = t(Mat()); Core.compare(alpha, Scalar(.6), open, Core.CMP_LT); val hole = t(Mat()); Core.bitwise_and(mine, open, hole)
    if (Core.countNonZero(hole) > 0) {
        val half = Size(max(1, r.width / 2).toDouble(), max(1, r.height / 2).toDouble()) // inpaint at half size: much faster
        val sm = t(Mat()); Imgproc.resize(roi, sm, half, 0.0, 0.0, Imgproc.INTER_AREA)
        val hm = t(Mat()); Imgproc.resize(hole, hm, half, 0.0, 0.0, Imgproc.INTER_NEAREST); Imgproc.dilate(hm, hm, t(disc(1)))
        val ip = t(Mat()); Photo.inpaint(sm, hm, ip, 9.0, Photo.INPAINT_TELEA)
        val ipBig = t(Mat()); Imgproc.resize(ip, ipBig, sz); val ipF = t(Mat()); ipBig.convertTo(ipF, CvType.CV_32FC3)
        val hb8 = t(Mat()); Imgproc.dilate(hole, hb8, t(disc(4))); val hb = t(f32(hb8, fade / 255))
        Imgproc.GaussianBlur(hb, hb, Size(0.0, 0.0), 6.0); mix(fr, ipF, hb)
    }
    // a scaled-up photo looks soft: sharpen it a little; add the video's grain so the clean photo does not stand out
    val sc = hypot(pose[0], pose[3]) * k
    if (sc > 1.3) { val bl = t(Mat()); Imgproc.GaussianBlur(head, bl, Size(0.0, 0.0), sc); Core.addWeighted(head, 1.6, bl, -.6, 0.0, head) }
    val grain = t(Mat(r.height, r.width, CvType.CV_32FC3)); Core.randn(grain, 0.0, 2.0); Core.add(head, grain, head)
    Core.multiply(alpha, Scalar(fade), alpha); mix(fr, head, alpha); fr.convertTo(roi, frame.type())
    trash.forEach { it.release() }
}
