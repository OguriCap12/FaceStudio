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
private const val VIDEO_SIDE = 1080 // long side used to find faces: plenty for the face models, quick to read
private const val HD = 1080 // the output keeps the clip's own resolution, up to 1080p

/** A person found in the user's video or photo. center is 0..1 of the frame. */
class Person(val thumb: Bitmap, val center: Point, val width: Double)

private class Track(var center: Point, var w: Double, val source: SourceFace?) {
    var pts: List<Point>? = null
    var raw: List<Point>? = null
    var vx = 0.0; var vy = 0.0
    var missed = 99
    val look = Look()
    fun predicted() = min(missed, 3).let { m -> Point(center.x + vx * m, center.y + vy * m) } // a lost face is not flung off-screen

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
            .setMinFaceDetectionConfidence(.5f).setMinFacePresenceConfidence(.5f) // .7 dropped blurred, moving faces
            .setMinTrackingConfidence(.5f).build()) // .75 re-ran detection on every fast move: the mesh jumped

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
    private var fps = 30

    // ---------- detection ----------

    /** check: skin-test each face here (tracking tests only the faces that pick a person up again, see assign). */
    private fun detect(b: Bitmap, ts: Long? = null, check: Boolean = true): List<List<Point>> {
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
        val real = if (!check) all else all.filter { p -> width(p) < .05 * b.width ||
            isFace(p, seg ?: segment(b, Size(b.width.toDouble(), b.height.toDouble())).also { seg = it }) }
        seg?.release()
        if (!check) return real // assign drops duplicates after it picks: a wider false mesh must not hide the real face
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
        val img = toRgb(bmp)
        return ai().identity(img, pts).also { img.release() }
    }

    private val aiDir = File(ctx.filesDir, "ai")
    private var aiSwap: AiSwap? = null
    private fun ai() = aiSwap ?: AiSwap(aiDir, Runtime.getRuntime().availableProcessors()).also { aiSwap = it }
    private var finderAi: FaceFinder? = null
    private fun finder() = finderAi ?: FaceFinder(aiDir, Runtime.getRuntime().availableProcessors()).also { finderAi = it }

    /** Where to look for a person this frame (px) and how far: their MediaPipe face if found, else where they should be. */
    private fun ref(t: Track, w: Int, h: Int): Pair<Point, Double>? {
        if (t.source == null) return null
        t.raw?.takeIf { t.missed == 0 }?.let { r -> val b = bounds(r); return Point(b.x + b.width / 2.0, b.y + b.height / 2.0) to .6 * b.width }
        val c = t.predicted(); return Point(c.x * w, c.y * h) to max(.06, 1.5 * t.w) * w * (1 + .1 * min(t.missed, 20))
    }

    /** 68 points per person in this frame (RGB) from SCRFD + 2DFAN4, which also find turned heads; each takes the nearest face in reach. */
    private fun find68(rgb: Mat, refs: List<Pair<Point, Double>?>): List<List<Point>?> {
        if (refs.all { it == null }) return refs.map { null }
        val boxes = finder().find(rgb).toMutableList()
        return refs.map { ref ->
            val (c, reach) = ref ?: return@map null
            fun d(b: DoubleArray) = hypot((b[0] + b[2]) / 2 - c.x, (b[1] + b[3]) / 2 - c.y)
            val b = boxes.minByOrNull(::d)?.takeIf { d(it) < reach } ?: return@map null
            boxes.remove(b); finder().landmarks(rgb, b)
        }
    }

    private var beardAi: Debeard? = null
    private fun debeard() = beardAi ?: Debeard(aiDir, Runtime.getRuntime().availableProcessors()).also { beardAi = it }

    // ---------- tracking ----------

    fun startTracks(people: List<Person>, sources: Map<Int, SourceFace>) {
        tracks = people.mapIndexed { i, p -> Track(p.center, p.width, sources[i]) }
    }

    /** Matches faces in this frame to the people, nearest first. Returns the people not found. */
    private fun assign(ts: List<Track>, dets: List<List<Point>>, w: Int, h: Int, wide: Boolean, skin: (List<Point>) -> Boolean): List<Track> {
        val cs = dets.map { center(it, w, h) }
        val ws = dets.map { width(it) / w }
        val pairs = ts.indices.flatMap { i -> cs.indices.map { j ->
            Triple(i, j, ts[i].predicted().let { c -> hypot(c.x - cs[j].x, c.y - cs[j].y) }) } }.sortedBy { it.third }
        val usedT = BooleanArray(ts.size); val usedD = BooleanArray(dets.size)
        for ((i, j, d) in pairs) {
            if (usedT[i] || usedD[j]) continue
            val t = ts[i]
            // Only a face near where this person was (searching wider the longer they are lost), and about the same size.
            val near = d < max(.06, 1.5 * t.w) * (if (wide) 1 + .1 * min(t.missed, 20) else 1.0); val size = ws[j] / max(t.w, 1e-3)
            // A face right where a person just was keeps following them unchecked (blur fails the skin test);
            // one that picks a person up again, or jumps, must be on face skin (a chest or a hand is not).
            if (near && size in .55..1.8 && ((t.missed <= 2 && d < .5 * t.w) || skin(dets[j]))) {
                usedT[i] = true; usedD[j] = true; t.update(dets[j], cs[j], ws[j])
                for (o in dets.indices) if (hypot(cs[o].x - cs[j].x, cs[o].y - cs[j].y) < .4 * ws[j]) usedD[o] = true // same face twice
            }
        }
        return ts.filterIndexed { i, _ -> !usedT[i] }
    }

    /** Looks again for one lost person in a crop around where they should be (finds small and fast faces). */
    private fun detectAround(b: Bitmap, t: Track): List<List<Point>> {
        val side = (t.w * b.width * 3.5 * (1 + .1 * min(t.missed, 20))).toInt().coerceIn(96, min(b.width, b.height))
        val c = t.predicted()
        val x = ((c.x * b.width).toInt() - side / 2).coerceIn(0, b.width - side)
        val y = ((c.y * b.height).toInt() - side / 2).coerceIn(0, b.height - side)
        val crop = Bitmap.createBitmap(b, x, y, side, side)
        val up = if (side < 384) Bitmap.createScaledBitmap(crop, 384, 384, true) else crop
        val sc = side.toDouble() / up.width
        val res = detect(up, check = false).map { p -> p.map { Point(x + it.x * sc, y + it.y * sc) } }
        if (up !== crop) up.recycle(); if (crop !== b) crop.recycle()
        return res
    }

    private fun updateTracks(b: Bitmap, ts: Long?) {
        if (tracks.none { it.source != null }) return
        tracks.forEach { it.missed++ }
        var seg: Mat? = null // the skin test segments the frame at most once, and only when it is needed
        val skin = { p: List<Point> -> width(p) < .05 * b.width ||
            isFace(p, seg ?: segment(b, Size(b.width.toDouble(), b.height.toDouble())).also { seg = it }) }
        val lost = assign(tracks, detect(b, ts, check = false), b.width, b.height, ts != null, skin)
        for (t in lost.filter { it.source != null && (it.missed < 2 * fps || ts == null) }) { // keep looking for 2 s
            val taken = tracks.filter { it.missed == 0 }
            val fresh = detectAround(b, t).filter { p -> val c = center(p, b.width, b.height)
                taken.none { hypot(it.center.x - c.x, it.center.y - c.y) < .5 * it.w } }
            assign(listOf(t), fresh, b.width, b.height, ts != null, skin)
        }
        seg?.release()
    }

    // ---------- one frame ----------

    /** fixed / fixed68: each person's 468 (MediaPipe) and 68 (side-view proof) points worked out beforehand (video),
     *  else found in this picture. fade (video): per person, how strongly the new face is shown. */
    fun process(input: Bitmap, bg: Mat?, hue: Int?, fixed: List<List<Point>?>? = null,
                fixed68: List<List<Point>?>? = null, fade: List<Double>? = null): Bitmap {
        val bmp = argb(input)
        val frame = toRgb(bmp)
        val needSeg = bg != null || hue != null
        val segMask = if (needSeg) segment(bmp, frame.size()) else null
        if (fixed == null) updateTracks(bmp, null)
        tracks.forEachIndexed { k, t ->
            val s = t.source ?: return@forEachIndexed
            val p = if (fixed != null) fixed[k] else t.pts?.takeIf { t.missed == 0 }
            val p68 = if (fixed68 != null) fixed68[k] else p?.let { q -> val b = bounds(q)
                find68(frame, listOf(Point(b.x + b.width / 2.0, b.y + b.height / 2.0) to .6 * b.width))[0] }
            if (p != null || p68 != null) {
                val f = fade?.get(k) ?: 1.0
                // beard removal needs MediaPipe's points: on full profiles (none) a little beard can show
                if (p != null && (t.look.beard ?: hasBeard(frame, p).also { t.look.beard = it })) debeard().apply(frame, p, t.look)
                ai().swap(frame, p68?.let { five68(it) } ?: five(p!!), p68, s, f, restore = if (t.look.beard == true) 1.0 else .8)
            } else { t.look.color = null; t.look.beardPrev?.release(); t.look.beardPrev = null } // after a cut or gap, start fresh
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

    // ---------- video ----------

    private fun videoFps(mmr: MediaMetadataRetriever): Int {
        val count = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)?.toInt() ?: return 30
        val durMs = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: return 30
        return (count * 1000f / max(1L, durMs)).roundToInt().coerceIn(1, 60)
    }

    /** hd: frames at the clip's own size, up to 1080p (for drawing); else small enough to find faces quickly. */
    private fun frames(mmr: MediaMetadataRetriever, n: Int, hd: Boolean, each: (Int, Bitmap) -> Unit) {
        val params = MediaMetadataRetriever.BitmapParams().apply { preferredConfig = Bitmap.Config.ARGB_8888 }
        val px = (mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toLongOrNull() ?: 0L) *
            (mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toLongOrNull() ?: 0L)
        val per = if (px > 2_100_000) 1 else BATCH // 4K frames are 33 MB each
        var i = 0
        while (i < n) {
            val batch = mmr.getFramesAtIndex(i, min(per, n - i), params)
            if (batch.isEmpty()) break
            for (f in batch) {
                val side = if (hd) min(1920, HD * max(f.width, f.height) / max(1, min(f.width, f.height))) else VIDEO_SIDE // encoders refuse wider
                val small = shrink(f, side, 16)
                if (small !== f) f.recycle()
                each(i, small); small.recycle(); i++
            }
        }
    }

    /**
     * Two passes. 1: find every person's face in every frame (at a small size). Then fill short gaps, drop one- or
     * two-frame mistakes (a chest or a hand taken for a face) and smooth with past and future frames.
     * 2: draw at the clip's own resolution. Video is read in one go per pass and encoded on the phone's video chip, with the sound.
     */
    fun processVideo(ctx: Context, uri: Uri, bg: Mat?, hue: Int?, onProgress: (Float) -> Unit): File {
        val mmr = MediaMetadataRetriever(); mmr.setDataSource(ctx, uri)
        val count = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)!!.toInt()
        fps = videoFps(mmr)
        val n = min(count, fps * MAX_SECONDS)
        val out = File(ctx.cacheDir, "faceStudio_${System.currentTimeMillis()}.mp4")
        var writer: Mp4Writer? = null
        try {
            val swapping = tracks.any { it.source != null }
            val path = List(tracks.size) { arrayOfNulls<FloatArray>(n) }
            val path68 = List(tracks.size) { arrayOfNulls<FloatArray>(n) }
            var tw = 1; var th = 1 // the size faces were found at
            if (swapping) frames(mmr, n, hd = false) { i, f ->
                tw = f.width; th = f.height
                updateTracks(f, i * 1000L / fps)
                tracks.forEachIndexed { k, t -> if (t.missed == 0) t.raw?.let { path[k][i] = flat(it) } }
                val rgb = toRgb(f)
                find68(rgb, tracks.map { ref(it, f.width, f.height) }).forEachIndexed { k, p -> if (p != null) {
                    path68[k][i] = flat(p)
                    val t = tracks[k]; if (t.missed > 0) { // MediaPipe lost the turned head: keep following it
                        val b = bounds(p); t.center = Point((b.x + b.width / 2.0) / f.width, (b.y + b.height / 2.0) / f.height); t.w = b.width.toDouble() / f.width
                    }
                } }
                rgb.release()
                onProgress(.4f * (i + 1) / n)
            }
            val smooth = path.map { clean(it, max(5, fps / 4)).also { _ -> it.fill(null) } } // bridge up to a quarter second
            val smooth68 = path68.map { clean(it, max(5, fps / 4)).also { _ -> it.fill(null) } }
            val p0 = if (swapping) .4f else 0f
            frames(mmr, n, hd = true) { i, f ->
                val sx = f.width.toDouble() / tw; val sy = f.height.toDouble() / th
                val res = process(f, bg, hue, smooth.map { a -> a[i]?.let { unflat(it, sx, sy) } },
                    smooth68.map { a -> a[i]?.let { unflat(it, sx, sy) } }, smooth68.map { a -> fadeAt(a, i) })
                val w = writer ?: Mp4Writer(out, res.width, res.height, fps, ctx, uri).also { writer = it }
                w.write(res); res.recycle()
                onProgress(p0 + (1 - p0) * (i + 1) / n)
            }
            writer?.finish() ?: error("Could not read the video's frames")
        } finally { mmr.release() }
        return out
    }

    private fun flat(p: List<Point>) = FloatArray(p.size * 2) { if (it % 2 == 0) p[it / 2].x.toFloat() else p[it / 2].y.toFloat() }
    private fun unflat(a: FloatArray, sx: Double, sy: Double) = List(a.size / 2) { Point(a[2 * it] * sx, a[2 * it + 1] * sy) }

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

    override fun close() { still.close(); tracker?.close(); seg?.close(); aiSwap?.close(); beardAi?.close(); finderAi?.close() }
}
