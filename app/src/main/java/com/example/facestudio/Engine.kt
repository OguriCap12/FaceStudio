package com.example.facestudio

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.net.Uri
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenter
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.imgproc.Subdiv2D
import java.io.File
import kotlin.math.*

const val MAX_SECONDS = 120
const val MAX_FACES = 4
private const val BATCH = 4 // frames decoded per call
private const val VIDEO_SIDE = 1080 // quality over speed

/** A replacement face: its picture, landmarks and mesh. */
private val MOUTH = intArrayOf(78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191)
private val MOUTH_SET = MOUTH.toSet()
private fun area(a: Point, b: Point, c: Point) = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)
private fun ellipse(r: Int) = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(2.0 * r + 1, 2.0 * r + 1))

class SourceFace(val img: Mat, val pts: List<Point>, val tris: List<IntArray>, val hair: DoubleArray?)

/** A person found in the user's video or photo. center is 0..1 of the frame. */
class Person(val thumb: Bitmap, val center: Point, val width: Double)

private class Track(var center: Point, var w: Double, val source: SourceFace?) {
    var pts: List<Point>? = null
    var raw: List<Point>? = null
    var vx = 0.0; var vy = 0.0
    fun predicted() = Point(center.x + vx * missed, center.y + vy * missed)
    var missed = 99

    /** Smooths jitter when the face is still, follows instantly when it moves fast. */
    fun update(p: List<Point>, c: Point, wn: Double) {
        raw = p; w = wn
        val old = pts
        pts = if (old == null || missed > 2) p else {
            val size = max(1.0, p.maxOf { it.x } - p.minOf { it.x })
            val move = hypot(p.sumOf { it.x } / p.size - old.sumOf { it.x } / old.size,
                             p.sumOf { it.y } / p.size - old.sumOf { it.y } / old.size)
            val a = (0.35 + move / (0.04 * size)).coerceAtMost(1.0)
            p.mapIndexed { k, q -> Point(old[k].x + a * (q.x - old[k].x), old[k].y + a * (q.y - old[k].y)) }
        }
        if (missed in 1..5) { vx = .5 * vx + .5 * (c.x - center.x) / missed; vy = .5 * vy + .5 * (c.y - center.y) / missed }
        else { vx = 0.0; vy = 0.0 }
        center = c; missed = 0
    }
}

class Engine(ctx: Context, video: Boolean = false) : AutoCloseable {
    private val app = ctx.applicationContext
    private fun landmarker(mode: RunningMode) = FaceLandmarker.createFromOptions(app,
        FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setDelegate(Delegate.GPU)
                .setModelAssetPath("face_landmarker.task").build())
            .setRunningMode(mode).setNumFaces(MAX_FACES)
            .setMinFaceDetectionConfidence(.5f).setMinFacePresenceConfidence(.7f)
            .setMinTrackingConfidence(.75f).build())

    private val still = landmarker(RunningMode.IMAGE)
    private val tracker = if (video) landmarker(RunningMode.VIDEO) else null
    private var seg: ImageSegmenter? = null
    private fun segmenter() = seg ?: ImageSegmenter.createFromOptions(app,
        ImageSegmenter.ImageSegmenterOptions.builder()
            .setBaseOptions(BaseOptions.builder().setDelegate(Delegate.CPU) // GPU delegate breaks this model on Mali ("batch size mismatch")
                .setModelAssetPath("selfie_multiclass_256x256.tflite").build())
            .setRunningMode(RunningMode.IMAGE)
            .setOutputCategoryMask(true).setOutputConfidenceMasks(false).build()).also { seg = it }

    private var tracks: List<Track> = emptyList()

    // ---------- detection ----------

    private fun detect(b: Bitmap, ts: Long? = null): List<List<Point>> {
        val img = BitmapImageBuilder(b).build()
        val r = if (ts != null && tracker != null) tracker.detectForVideo(img, ts) else still.detect(img)
        val all = r.faceLandmarks().map { lm ->
            lm.take(468).map {
                Point((it.x() * b.width).toDouble().coerceIn(0.0, b.width - 1.0),
                      (it.y() * b.height).toDouble().coerceIn(0.0, b.height - 1.0))
            }
        }.sortedByDescending { width(it) }
        // The face mesh draws a face shape on anything; keep only those mostly on face skin (not a chest or a hand).
        var seg: Mat? = null
        val real = all.filter { p -> width(p) < .05 * b.width ||
            isFace(p, seg ?: segment(b, Size(b.width.toDouble(), b.height.toDouble())).also { seg = it }) }
        seg?.release()
        // The same face can come back twice: keep one, or it gets pasted twice and looks ghosted.
        val kept = mutableListOf<List<Point>>()
        for (p in real) if (kept.none { k -> hypot(mean(k).x - mean(p).x, mean(k).y - mean(p).y) < .4 * width(k) }) kept += p
        return kept
    }

    private fun isFace(p: List<Point>, seg: Mat): Boolean {
        val r = clip(Imgproc.boundingRect(MatOfPoint(*p.toTypedArray())), seg) ?: return false
        val q = p.map { Point(it.x - r.x, it.y - r.y) }
        val hull = MatOfInt(); val mp = MatOfPoint(*q.toTypedArray()); Imgproc.convexHull(mp, hull)
        val poly = MatOfPoint(*hull.toArray().map { q[it] }.toTypedArray())
        val m = Mat.zeros(r.height, r.width, CvType.CV_8UC1); Imgproc.fillConvexPoly(m, poly, Scalar(255.0))
        val sr = seg.submat(r); val f = Mat(); Core.compare(sr, Scalar(3.0), f, Core.CMP_EQ); Core.bitwise_and(f, m, f)
        val ok = Core.countNonZero(f) > 0.3 * max(1, Core.countNonZero(m))
        listOf(hull, mp, poly, m, sr, f).forEach { it.release() }
        return ok
    }

    private fun width(p: List<Point>) = p.maxOf { it.x } - p.minOf { it.x }
    private fun mean(p: List<Point>) = Point(p.sumOf { it.x } / p.size, p.sumOf { it.y } / p.size)

    private fun center(p: List<Point>, w: Int, h: Int) =
        Point(p.sumOf { it.x } / p.size / w, p.sumOf { it.y } / p.size / h)

    /** People in one picture, left to right, with a cropped face each. */
    fun scan(input: Bitmap): List<Person> {
        val b = argb(input)
        return detect(b).map { p ->
            val r = Imgproc.boundingRect(MatOfPoint(*p.toTypedArray()))
            val pad = r.width / 4
            val x = max(0, r.x - pad); val y = max(0, r.y - pad)
            val w = min(b.width - x, r.width + 2 * pad); val h = min(b.height - y, r.height + 2 * pad)
            Person(Bitmap.createBitmap(b, x, y, max(1, w), max(1, h)), center(p, b.width, b.height), width(p) / b.width)
        }.sortedBy { it.center.x }
    }

    /** People in a video: the first of a few early frames that has a face. */
    fun scanVideo(ctx: Context, uri: Uri): List<Person> {
        val mmr = MediaMetadataRetriever(); mmr.setDataSource(ctx, uri)
        try {
            val fps = videoFps(mmr)
            val count = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)?.toInt() ?: 1
            for (k in listOf(0, fps / 2, fps, 2 * fps, 3 * fps).filter { it < count }) {
                val f = mmr.getFrameAtIndex(k) ?: continue
                val found = scan(shrink(f, VIDEO_SIDE, 16)); f.recycle()
                if (found.isNotEmpty()) return found
            }
            return emptyList()
        } finally { mmr.release() }
    }

    fun makeSource(input: Bitmap): SourceFace? {
        val bmp = shrink(argb(input), 1536)
        val pts = detect(bmp).maxByOrNull { p -> p.maxOf { it.x } - p.minOf { it.x } } ?: return null
        val sub = Subdiv2D(Rect(0, 0, bmp.width, bmp.height))
        pts.forEach { sub.insert(it) }
        val tl = MatOfFloat6(); sub.getTriangleList(tl)
        val a = tl.toArray(); val tris = mutableListOf<IntArray>()
        for (i in a.indices step 6) {
            val idx = IntArray(3) { k -> nearest(pts, a[i + 2 * k].toDouble(), a[i + 2 * k + 1].toDouble()) }
            if (idx.all { it >= 0 } && idx.distinct().size == 3) tris += idx
        }
        val img = toRgb(bmp)
        return SourceFace(img, pts, tris, hairColor(img, segment(bmp, img.size())))
    }

    private fun nearest(p: List<Point>, x: Double, y: Double): Int {
        var best = -1; var bd = 0.25
        p.forEachIndexed { i, q -> val dd = (q.x - x) * (q.x - x) + (q.y - y) * (q.y - y); if (dd < bd) { bd = dd; best = i } }
        return best
    }

    // ---------- tracking ----------

    fun startTracks(people: List<Person>, sources: Map<Int, SourceFace>) {
        tracks = people.mapIndexed { i, p -> Track(p.center, p.width, sources[i]) }
    }

    /** Matches faces in this frame to the people, nearest first. Returns the people not found. */
    private fun assign(ts: List<Track>, dets: List<List<Point>>, w: Int, h: Int): List<Track> {
        val cs = dets.map { center(it, w, h) }
        val ws = dets.map { width(it) / w }
        val pairs = ts.indices.flatMap { i -> cs.indices.map { j ->
            Triple(i, j, ts[i].predicted().let { c -> hypot(c.x - cs[j].x, c.y - cs[j].y) }) } }.sortedBy { it.third }
        val usedT = BooleanArray(ts.size); val usedD = BooleanArray(dets.size)
        for ((i, j, d) in pairs) {
            // Only a face near where this person was, and about the same size (a chest or a hand is not).
            val near = d < max(.06, 1.5 * ts[i].w); val size = ws[j] / max(ts[i].w, 1e-3)
            if (!usedT[i] && !usedD[j] && near && size in .55..1.8) {
                usedT[i] = true; usedD[j] = true; ts[i].update(dets[j], cs[j], ws[j])
            }
        }
        return ts.filterIndexed { i, _ -> !usedT[i] }
    }

    /** Looks again for one lost person in a crop around where they should be (finds small and fast faces). */
    private fun detectAround(b: Bitmap, t: Track): List<List<Point>> {
        val side = (t.w * b.width * 3.5).toInt().coerceIn(96, min(b.width, b.height))
        val c = t.predicted()
        val x = ((c.x * b.width).toInt() - side / 2).coerceIn(0, b.width - side)
        val y = ((c.y * b.height).toInt() - side / 2).coerceIn(0, b.height - side)
        val crop = Bitmap.createBitmap(b, x, y, side, side)
        val up = if (side < 384) Bitmap.createScaledBitmap(crop, 384, 384, true) else crop
        val sc = side.toDouble() / up.width
        val res = detect(up).map { p -> p.map { Point(x + it.x * sc, y + it.y * sc) } }
        if (up !== crop) up.recycle(); if (crop !== b) crop.recycle()
        return res
    }

    private fun updateTracks(b: Bitmap, ts: Long?) {
        if (tracks.none { it.source != null }) return
        tracks.forEach { it.missed++ }
        val lost = assign(tracks, detect(b, ts), b.width, b.height)
        for (t in lost.filter { it.source != null && (it.missed < 15 || ts == null) }) {
            val taken = tracks.filter { it.missed == 0 }
            val fresh = detectAround(b, t).filter { p -> val c = center(p, b.width, b.height)
                taken.none { hypot(it.center.x - c.x, it.center.y - c.y) < .5 * it.w } }
            assign(listOf(t), fresh, b.width, b.height)
        }
    }

    // ---------- one frame ----------

    /** fixed: face positions per person worked out beforehand (video), else found in this picture. */
    fun process(input: Bitmap, bg: Mat?, hue: Int?, fixed: List<List<Point>?>? = null): Bitmap {
        val bmp = argb(input)
        val frame = toRgb(bmp)
        val needSeg = bg != null || hue != null || tracks.any { it.source != null }
        val segMask = if (needSeg) segment(bmp, frame.size()) else null
        if (fixed == null) updateTracks(bmp, null)
        tracks.forEachIndexed { k, t ->
            val s = t.source ?: return@forEachIndexed
            val p = if (fixed != null) fixed[k] else t.pts?.takeIf { t.missed == 0 }
            if (p != null) {
                swapFace(frame, s, p, segMask)
                if (s.hair != null && segMask != null) recolorHair(frame, segMask, p, s.hair)
            }
        }
        if (hue != null && segMask != null) recolor(frame, segMask, hue)
        if (bg != null && segMask != null) {
            val bgR = Mat(); Imgproc.resize(bg, bgR, frame.size())
            val m = Mat(); Core.compare(segMask, Scalar(0.0), m, Core.CMP_EQ)
            bgR.copyTo(frame, m); bgR.release(); m.release()
        }
        segMask?.release()
        return toBitmap(frame).also { frame.release() }
    }

    /**
     * Warps the new face only where it really lands (no black gaps, no folded triangles, mouth left open),
     * keeps the person's own hair, glasses and background in front, matches colour and shading, feathers the edge.
     */
    private fun swapFace(frame: Mat, s: SourceFace, dst: List<Point>, seg: Mat?) {
        val box = Imgproc.boundingRect(MatOfPoint(*dst.toTypedArray()))
        val fw = max(box.width, box.height)
        val pad = (fw * 0.15).toInt() + 2
        val r = clip(Rect(box.x - pad, box.y - pad, box.width + 2 * pad, box.height + 2 * pad), frame) ?: return
        if (r.width < 8 || r.height < 8) return
        val d = dst.map { Point(it.x - r.x, it.y - r.y) }
        val warped = Mat.zeros(r.height, r.width, frame.type())
        val mask = Mat.zeros(r.height, r.width, CvType.CV_8UC1)
        for (t in s.tris) {
            if (t.all { it in MOUTH_SET }) continue
            val sp = t.map { s.pts[it] }; val dp = t.map { d[it] }
            val a = area(dp[0], dp[1], dp[2])
            if (abs(a) < 0.5 || a * area(sp[0], sp[1], sp[2]) < 0) continue // folded on a turned head
            warpTri(s.img, warped, mask, sp, dp)
        }
        val mouth = MatOfPoint(*MOUTH.map { d[it] }.toTypedArray())
        Imgproc.fillPoly(mask, listOf(mouth), Scalar(0.0)) // real teeth and tongue stay visible
        if (seg != null) { // only face and body skin is replaced
            val sr = seg.submat(r); val keep = Mat(); Core.inRange(sr, Scalar(2.0), Scalar(3.0), keep)
            val m2 = Mat(); Core.bitwise_and(mask, keep, m2)
            if (Core.countNonZero(m2) > 0.6 * Core.countNonZero(mask)) m2.copyTo(mask)
            listOf(sr, keep, m2).forEach { it.release() }
        }
        if (Core.countNonZero(mask) < 50) { listOf(warped, mask, mouth).forEach { it.release() }; return }
        val roi = frame.submat(r)
        matchColor(warped, roi, mask)
        relight(warped, roi, mask, fw)
        val k = (fw * 0.03).toInt().coerceAtLeast(2)
        Imgproc.erode(mask, mask, ellipse(2 * k))
        val alpha = Mat(); mask.convertTo(alpha, CvType.CV_32F, 1 / 255.0)
        Imgproc.GaussianBlur(alpha, alpha, Size(4.0 * k + 1, 4.0 * k + 1), 0.0)
        val a3 = Mat(); Core.merge(listOf(alpha, alpha, alpha), a3)
        val wf = Mat(); warped.convertTo(wf, CvType.CV_32FC3); val rf = Mat(); roi.convertTo(rf, CvType.CV_32FC3)
        Core.subtract(wf, rf, wf); Core.multiply(wf, a3, wf); Core.add(rf, wf, rf); rf.convertTo(roi, frame.type())
        listOf(warped, mask, mouth, roi, alpha, a3, wf, rf).forEach { it.release() }
    }

    /** Moves the person's shading (light direction, shadows) onto the new face: ratio of blurred images. */
    private fun relight(src: Mat, dst: Mat, mask: Mat, fw: Int) {
        val ks = ((fw / 6) or 1).coerceAtLeast(3).toDouble(); val sz = Size(ks, ks)
        val m = Mat(); mask.convertTo(m, CvType.CV_32F, 1 / 255.0); val m3 = Mat(); Core.merge(listOf(m, m, m), m3)
        fun low(x: Mat): Mat { val f = Mat(); x.convertTo(f, CvType.CV_32FC3); Core.multiply(f, m3, f)
            Imgproc.GaussianBlur(f, f, sz, 0.0); Core.add(f, Scalar.all(1.0), f); return f }
        val ls = low(src); val ld = low(dst); val g = Mat(); Core.divide(ld, ls, g)
        Core.min(g, Scalar.all(1.5), g); Core.max(g, Scalar.all(0.67), g)
        val sf = Mat(); src.convertTo(sf, CvType.CV_32FC3); Core.multiply(sf, g, sf); sf.convertTo(src, src.type())
        listOf(m, m3, ls, ld, g, sf).forEach { it.release() }
    }

    /** Gives the new face the lighting and skin tone of the face it covers (Lab mean and spread). */
    private fun matchColor(src: Mat, dst: Mat, mask: Mat) {
        val inner = Mat()
        Imgproc.erode(mask, inner, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(9.0, 9.0)))
        if (Core.countNonZero(inner) < 50) { inner.release(); return }
        val a = Mat(); val b = Mat()
        Imgproc.cvtColor(src, a, Imgproc.COLOR_RGB2Lab); Imgproc.cvtColor(dst, b, Imgproc.COLOR_RGB2Lab)
        val ma = MatOfDouble(); val sa = MatOfDouble(); val mb = MatOfDouble(); val sb = MatOfDouble()
        Core.meanStdDev(a, ma, sa, inner); Core.meanStdDev(b, mb, sb, inner)
        val m1 = ma.toArray(); val s1 = sa.toArray(); val m2 = mb.toArray(); val s2 = sb.toArray()
        val ch = ArrayList<Mat>(); Core.split(a, ch)
        for (c in 0..2) {
            val g = (s2[c] / max(s1[c], 1.0)).coerceIn(if (c == 0) 0.7 else 0.85, if (c == 0) 1.4 else 1.2)
            ch[c].convertTo(ch[c], -1, g, m2[c] - g * m1[c])
        }
        Core.merge(ch, a); Imgproc.cvtColor(a, src, Imgproc.COLOR_Lab2RGB)
        (listOf(inner, a, b, ma, sa, mb, sb) + ch).forEach { it.release() }
    }

    private fun warpTri(src: Mat, dst: Mat, cover: Mat, s: List<Point>, d: List<Point>) {
        val r1 = clip(Imgproc.boundingRect(MatOfPoint(*s.toTypedArray())), src) ?: return
        val r2 = clip(Imgproc.boundingRect(MatOfPoint(*d.toTypedArray())), dst) ?: return
        val s1 = MatOfPoint2f(*s.map { Point(it.x - r1.x, it.y - r1.y) }.toTypedArray())
        val dRel = d.map { Point(it.x - r2.x, it.y - r2.y) }
        val m = Imgproc.getAffineTransform(s1, MatOfPoint2f(*dRel.toTypedArray()))
        val sub = src.submat(r1); val patch = Mat()
        Imgproc.warpAffine(sub, patch, m, r2.size(), Imgproc.INTER_CUBIC, Core.BORDER_REFLECT_101)
        val mask = Mat.zeros(r2.height, r2.width, CvType.CV_8UC1)
        Imgproc.fillConvexPoly(mask, MatOfPoint(*dRel.toTypedArray()), Scalar(255.0))
        val dr = dst.submat(r2); patch.copyTo(dr, mask)
        val cr = cover.submat(r2); Core.bitwise_or(cr, mask, cr)
        listOf(sub, patch, mask, m, s1, dr, cr).forEach { it.release() }
    }

    private fun clip(r: Rect, m: Mat): Rect? {
        val x1 = max(r.x, 0); val y1 = max(r.y, 0)
        val x2 = min(r.x + r.width + 1, m.cols()); val y2 = min(r.y + r.height + 1, m.rows())
        return if (x2 > x1 && y2 > y1) Rect(x1, y1, x2 - x1, y2 - y1) else null
    }

    private fun segment(b: Bitmap, size: Size): Mat {
        val mp = segmenter().segment(BitmapImageBuilder(b).build()).categoryMask().get()
        val buf = ByteBufferExtractor.extract(mp); buf.rewind()
        val bytes = ByteArray(buf.remaining()); buf.get(bytes)
        val small = Mat(mp.height, mp.width, CvType.CV_8UC1); small.put(0, 0, bytes)
        val full = Mat(); Imgproc.resize(small, full, size, 0.0, 0.0, Imgproc.INTER_NEAREST)
        Imgproc.medianBlur(full, full, 5); small.release()
        return full
    }

    private fun recolor(frame: Mat, seg: Mat, hue: Int) {
        val mask = Mat(); Core.compare(seg, Scalar(4.0), mask, Core.CMP_EQ)
        val hsv = Mat(); Imgproc.cvtColor(frame, hsv, Imgproc.COLOR_RGB2HSV)
        val ch = ArrayList<Mat>(); Core.split(hsv, ch)
        ch[0].setTo(Scalar(hue.toDouble())); ch[1].setTo(Scalar(200.0))
        Core.merge(ch, hsv)
        val rec = Mat(); Imgproc.cvtColor(hsv, rec, Imgproc.COLOR_HSV2RGB)
        rec.copyTo(frame, mask)
        listOf(mask, hsv, rec).plus(ch).forEach { it.release() }
    }

    /** Mean Lab colour of the hair in a picture (segmenter class 1), or null if there is little hair. */
    private fun hairColor(img: Mat, segMask: Mat): DoubleArray? {
        val m = Mat(); Core.compare(segMask, Scalar(1.0), m, Core.CMP_EQ)
        try {
            if (Core.countNonZero(m) < 400) return null
            val lab = Mat(); Imgproc.cvtColor(img, lab, Imgproc.COLOR_RGB2Lab)
            val mean = Core.mean(lab, m); lab.release()
            return doubleArrayOf(mean.`val`[0], mean.`val`[1], mean.`val`[2])
        } finally { m.release(); segMask.release() }
    }

    /** Shifts the colour of the hair around this face towards the new face's hair; keeps its strands and shading. */
    private fun recolorHair(frame: Mat, segMask: Mat, face: List<Point>, target: DoubleArray) {
        val b = Imgproc.boundingRect(MatOfPoint(*face.toTypedArray()))
        val r = clip(Rect(b.x - (b.width * .6).toInt(), b.y - (b.height * .9).toInt(),
            (b.width * 2.2).toInt(), (b.height * 2.0).toInt()), frame) ?: return
        val m = Mat(); Core.compare(segMask.submat(r), Scalar(1.0), m, Core.CMP_EQ)
        if (Core.countNonZero(m) < 200) { m.release(); return }
        val roi = frame.submat(r)
        val lab = Mat(); Imgproc.cvtColor(roi, lab, Imgproc.COLOR_RGB2Lab)
        val mean = Core.mean(lab, m)
        val ch = ArrayList<Mat>(); Core.split(lab, ch)
        for (c in 0..2) ch[c].convertTo(ch[c], -1, 1.0, (target[c] - mean.`val`[c]) * if (c == 0) .8 else 1.0)
        Core.merge(ch, lab)
        val rec = Mat(); Imgproc.cvtColor(lab, rec, Imgproc.COLOR_Lab2RGB)
        // soft edge so the hair line does not look cut out
        val a = Mat(); m.convertTo(a, CvType.CV_32F, 1 / 255.0); Imgproc.GaussianBlur(a, a, Size(9.0, 9.0), 0.0)
        val a3 = Mat(); Core.merge(listOf(a, a, a), a3)
        val rf = Mat(); rec.convertTo(rf, CvType.CV_32FC3); val of = Mat(); roi.convertTo(of, CvType.CV_32FC3)
        Core.subtract(rf, of, rf); Core.multiply(rf, a3, rf); Core.add(of, rf, of); of.convertTo(roi, frame.type())
        (listOf(m, roi, lab, rec, a, a3, rf, of) + ch).forEach { it.release() }
    }

    // ---------- video ----------

    private fun videoFps(mmr: MediaMetadataRetriever): Int {
        val count = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)?.toInt() ?: return 30
        val durMs = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: return 30
        return (count * 1000f / max(1L, durMs)).roundToInt().coerceIn(1, 60)
    }

    private fun frames(mmr: MediaMetadataRetriever, n: Int, each: (Int, Bitmap) -> Unit) {
        val params = MediaMetadataRetriever.BitmapParams().apply { preferredConfig = Bitmap.Config.ARGB_8888 }
        var i = 0
        while (i < n) {
            val batch = mmr.getFramesAtIndex(i, min(BATCH, n - i), params)
            if (batch.isEmpty()) break
            for (f in batch) {
                val small = shrink(f, VIDEO_SIDE, 16)
                if (small !== f) f.recycle()
                each(i, small); small.recycle(); i++
            }
        }
    }

    /**
     * Two passes. 1: find every person's face in every frame. Then drop one- or two-frame mistakes
     * (a chest or a hand taken for a face), fill short gaps and smooth with past and future frames.
     * 2: draw. Video is read in one go per pass and encoded on the phone's video chip, with the sound.
     */
    fun processVideo(ctx: Context, uri: Uri, bg: Mat?, hue: Int?, onProgress: (Float) -> Unit): File {
        val mmr = MediaMetadataRetriever(); mmr.setDataSource(ctx, uri)
        val count = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)!!.toInt()
        val fps = videoFps(mmr)
        val n = min(count, fps * MAX_SECONDS)
        val out = File(ctx.cacheDir, "faceStudio_${System.currentTimeMillis()}.mp4")
        var writer: Mp4Writer? = null
        try {
            val swapping = tracks.any { it.source != null }
            val path = List(tracks.size) { arrayOfNulls<FloatArray>(n) }
            if (swapping) frames(mmr, n) { i, f ->
                updateTracks(f, i * 1000L / fps)
                tracks.forEachIndexed { k, t -> if (t.missed == 0) t.raw?.let { path[k][i] = flat(it) } }
                onProgress(.4f * (i + 1) / n)
            }
            val smooth = path.map { clean(it) }
            val p0 = if (swapping) .4f else 0f
            frames(mmr, n) { i, f ->
                val res = process(f, bg, hue, smooth.map { a -> a[i]?.let { unflat(it) } })
                val w = writer ?: Mp4Writer(out, res.width, res.height, fps, ctx, uri).also { writer = it }
                w.write(res); res.recycle()
                onProgress(p0 + (1 - p0) * (i + 1) / n)
            }
            writer?.finish() ?: error("Could not read the video's frames")
        } finally { mmr.release() }
        return out
    }

    private fun flat(p: List<Point>) = FloatArray(p.size * 2) { if (it % 2 == 0) p[it / 2].x.toFloat() else p[it / 2].y.toFloat() }
    private fun unflat(a: FloatArray) = List(a.size / 2) { Point(a[2 * it].toDouble(), a[2 * it + 1].toDouble()) }

    private fun clean(src: Array<FloatArray?>): Array<FloatArray?> {
        val n = src.size; val a = src.copyOf()
        var i = 0
        while (i < n) { // a face seen for under 3 frames in a row is a mistake
            if (a[i] == null) { i++; continue }
            var j = i; while (j < n && a[j] != null) j++
            if (j - i < 3 && n >= 3) for (x in i until j) a[x] = null
            i = j
        }
        i = 0
        while (i < n) { // fill gaps up to 5 frames
            if (a[i] != null) { i++; continue }
            var j = i; while (j < n && a[j] == null) j++
            if (i > 0 && j < n && j - i <= 5) {
                val p = a[i - 1]!!; val q = a[j]!!
                for (x in i until j) { val u = (x - i + 1f) / (j - i + 1); a[x] = FloatArray(p.size) { p[it] + (q[it] - p[it]) * u } }
            }
            i = j
        }
        val wt = floatArrayOf(1f, 4f, 6f, 4f, 1f)
        return Array(n) { x ->
            val c = a[x] ?: return@Array null
            val fw = (0 until c.size / 2).maxOf { c[2 * it] } - (0 until c.size / 2).minOf { c[2 * it] }
            val prev = a.getOrNull(x - 1)
            val fast = prev != null && abs(prev[0] - c[0]) + abs(prev[1] - c[1]) > .08f * fw
            val r = if (fast) 1 else 2 // fast motion: smooth less so the face does not trail behind
            val acc = FloatArray(c.size); var ws = 0f
            for (d in -r..r) { val q = a.getOrNull(x + d) ?: continue; val w = wt[d + 2]; for (t in acc.indices) acc[t] += q[t] * w; ws += w }
            for (t in acc.indices) acc[t] /= ws
            acc
        }
    }

    fun shrink(b: Bitmap, maxSide: Int = 720, align: Int = 2): Bitmap {
        val s = min(1f, maxSide.toFloat() / max(b.width, b.height))
        val w = max(align, (b.width * s).toInt() / align * align); val h = max(align, (b.height * s).toInt() / align * align)
        return if (w == b.width && h == b.height) b else Bitmap.createScaledBitmap(b, w, h, true)
    }

    private fun argb(b: Bitmap) = if (b.config == Bitmap.Config.ARGB_8888) b else b.copy(Bitmap.Config.ARGB_8888, false)

    fun toRgb(b: Bitmap): Mat {
        val m = Mat(); Utils.bitmapToMat(argb(b), m)
        Imgproc.cvtColor(m, m, Imgproc.COLOR_RGBA2RGB); return m
    }

    private fun toBitmap(m: Mat): Bitmap {
        val rgba = Mat(); Imgproc.cvtColor(m, rgba, Imgproc.COLOR_RGB2RGBA)
        val b = Bitmap.createBitmap(m.cols(), m.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, b); rgba.release(); return b
    }

    override fun close() { still.close(); tracker?.close(); seg?.close() }
}
