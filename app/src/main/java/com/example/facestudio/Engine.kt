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
import org.jcodec.api.android.AndroidSequenceEncoder
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.imgproc.Subdiv2D
import org.opencv.photo.Photo
import java.io.File
import kotlin.math.*

const val MAX_SECONDS = 120

class Engine(ctx: Context) : AutoCloseable {
    private val faces = FaceLandmarker.createFromOptions(ctx,
        FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setDelegate(Delegate.GPU)
                .setModelAssetPath("face_landmarker.task").build())
            .setRunningMode(RunningMode.IMAGE).setNumFaces(1).build())
    private val segmenter = ImageSegmenter.createFromOptions(ctx,
        ImageSegmenter.ImageSegmenterOptions.builder()
            .setBaseOptions(BaseOptions.builder().setDelegate(Delegate.CPU) // GPU delegate breaks this model on Mali ("batch size mismatch")
                .setModelAssetPath("selfie_multiclass_256x256.tflite").build())
            .setRunningMode(RunningMode.IMAGE)
            .setOutputCategoryMask(true).setOutputConfidenceMasks(false).build())

    private var srcFace: Mat? = null
    private var srcPts: List<Point> = emptyList()
    private var tris: List<IntArray> = emptyList()

    private fun landmarks(b: Bitmap): List<Point>? {
        val lm = faces.detect(BitmapImageBuilder(b).build()).faceLandmarks().firstOrNull() ?: return null
        return lm.take(468).map {
            Point((it.x() * b.width).toDouble().coerceIn(0.0, b.width - 1.0),
                  (it.y() * b.height).toDouble().coerceIn(0.0, b.height - 1.0))
        }
    }

    fun setFace(b: Bitmap): Boolean {
        val bmp = argb(b)
        val pts = landmarks(bmp) ?: return false
        srcFace = toRgb(bmp); srcPts = pts
        val sub = Subdiv2D(Rect(0, 0, bmp.width, bmp.height))
        pts.forEach { sub.insert(it) }
        val tl = MatOfFloat6(); sub.getTriangleList(tl)
        val a = tl.toArray(); val out = mutableListOf<IntArray>()
        for (i in a.indices step 6) {
            val idx = IntArray(3) { k -> nearest(pts, a[i + 2 * k].toDouble(), a[i + 2 * k + 1].toDouble()) }
            if (idx.all { it >= 0 } && idx.distinct().size == 3) out += idx
        }
        tris = out; return true
    }

    private fun nearest(p: List<Point>, x: Double, y: Double): Int {
        p.forEachIndexed { i, q -> if (abs(q.x - x) < 1 && abs(q.y - y) < 1) return i }
        return -1
    }

    fun process(input: Bitmap, bg: Mat?, hue: Int?): Bitmap {
        val bmp = argb(input)
        val frame = toRgb(bmp)
        val seg = if (bg != null || hue != null) segment(bmp, frame.size()) else null
        if (srcFace != null) swapFace(frame, bmp)
        if (hue != null && seg != null) recolor(frame, seg, hue)
        if (bg != null && seg != null) {
            val bgR = Mat(); Imgproc.resize(bg, bgR, frame.size())
            val m = Mat(); Core.compare(seg, Scalar(0.0), m, Core.CMP_EQ)
            bgR.copyTo(frame, m); bgR.release(); m.release()
        }
        seg?.release()
        return toBitmap(frame).also { frame.release() }
    }

    // ---- END OF PART 1 ----

        private fun swapFace(frame: Mat, bmp: Bitmap) {
        val src = srcFace ?: return
        val dst = landmarks(bmp) ?: return
        val warped = Mat.zeros(frame.size(), frame.type())
        for (t in tris) warpTri(src, warped, t.map { srcPts[it] }, t.map { dst[it] })
        val hull = MatOfInt(); Imgproc.convexHull(MatOfPoint(*dst.toTypedArray()), hull)
        val hullPts = MatOfPoint(*hull.toArray().map { dst[it] }.toTypedArray())
        val mask = Mat.zeros(frame.size(), CvType.CV_8UC1)
        Imgproc.fillConvexPoly(mask, hullPts, Scalar(255.0))
        val r = Imgproc.boundingRect(hullPts)
        try {
            val out = Mat()
            Photo.seamlessClone(warped, frame, mask, Point(r.x + r.width / 2.0, r.y + r.height / 2.0), out, Photo.NORMAL_CLONE)
            out.copyTo(frame); out.release()
        } catch (e: Exception) { warped.copyTo(frame, mask) }
        warped.release(); mask.release()
    }

    private fun warpTri(src: Mat, dst: Mat, s: List<Point>, d: List<Point>) {
        val r1 = clip(Imgproc.boundingRect(MatOfPoint(*s.toTypedArray())), src) ?: return
        val r2 = clip(Imgproc.boundingRect(MatOfPoint(*d.toTypedArray())), dst) ?: return
        val s1 = MatOfPoint2f(*s.map { Point(it.x - r1.x, it.y - r1.y) }.toTypedArray())
        val dRel = d.map { Point(it.x - r2.x, it.y - r2.y) }
        val m = Imgproc.getAffineTransform(s1, MatOfPoint2f(*dRel.toTypedArray()))
        val patch = Mat()
        Imgproc.warpAffine(src.submat(r1), patch, m, r2.size(), Imgproc.INTER_LINEAR, Core.BORDER_REFLECT_101)
        val mask = Mat.zeros(r2.height, r2.width, CvType.CV_8UC1)
        Imgproc.fillConvexPoly(mask, MatOfPoint(*dRel.toTypedArray()), Scalar(255.0))
        patch.copyTo(dst.submat(r2), mask)
        patch.release(); mask.release(); m.release(); s1.release()
    }

    private fun clip(r: Rect, m: Mat): Rect? {
        val x1 = max(r.x, 0); val y1 = max(r.y, 0)
        val x2 = min(r.x + r.width + 1, m.cols()); val y2 = min(r.y + r.height + 1, m.rows())
        return if (x2 > x1 && y2 > y1) Rect(x1, y1, x2 - x1, y2 - y1) else null
    }

    private fun segment(b: Bitmap, size: Size): Mat {
        val mp = segmenter.segment(BitmapImageBuilder(b).build()).categoryMask().get()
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

    fun processVideo(ctx: Context, uri: Uri, bg: Mat?, hue: Int?, onProgress: (Float) -> Unit): File {
        val mmr = MediaMetadataRetriever(); mmr.setDataSource(ctx, uri)
        val count = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)!!.toInt()
        val durMs = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)!!.toLong()
        val fps = (count * 1000f / durMs).roundToInt().coerceIn(1, 60)
        val n = min(count, fps * MAX_SECONDS)
        val out = File(ctx.cacheDir, "faceStudio_${System.currentTimeMillis()}.mp4")
        val enc = AndroidSequenceEncoder.createSequenceEncoder(out, fps)
        for (i in 0 until n) {
            val f = mmr.getFrameAtIndex(i) ?: continue
            enc.encodeImage(process(shrink(f), bg, hue))
            f.recycle()
            onProgress((i + 1f) / n)
        }
        enc.finish(); mmr.release()
        return out
    }

    fun shrink(b: Bitmap, maxSide: Int = 720): Bitmap {
        val s = min(1f, maxSide.toFloat() / max(b.width, b.height))
        return Bitmap.createScaledBitmap(b, (b.width * s).toInt() / 2 * 2, (b.height * s).toInt() / 2 * 2, true)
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

    override fun close() { faces.close(); segmenter.close() }
}
// ---- END OF FILE ----
    
