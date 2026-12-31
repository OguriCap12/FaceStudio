package com.example.facestudio

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Paint
import android.graphics.Rect
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.view.Surface
import java.io.File
import java.nio.ByteBuffer

/** H.264 on the phone's hardware encoder (far faster than a software encoder), plus the source video's sound. */
class Mp4Writer(file: File, private val w: Int, private val h: Int, private val fps: Int, ctx: Context, src: Uri) {
    private val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
    private val muxer = MediaMuxer(file.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
    private val surface: Surface
    private val info = MediaCodec.BufferInfo()
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val dstRect = Rect(0, 0, w, h)
    private var track = -1
    private var frames = 0L
    private val audio = MediaExtractor()
    private var audioIn = -1
    private var audioOut = -1

    init {
        val f = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, w, h).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            setInteger(MediaFormat.KEY_BIT_RATE, (w.toLong() * h * fps / 5).toInt().coerceIn(4_000_000, 20_000_000))
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }
        codec.configure(f, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        surface = codec.createInputSurface()
        codec.start()
        runCatching {
            audio.setDataSource(ctx, src, null)
            audioIn = (0 until audio.trackCount).firstOrNull {
                audio.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
            } ?: -1
        }
    }

    fun write(b: Bitmap) {
        val c = surface.lockHardwareCanvas()
        c.drawBitmap(b, null, dstRect, paint)
        surface.unlockCanvasAndPost(c)
        drain(false)
    }

    private fun drain(end: Boolean) {
        var waits = 0
        while (true) {
            val i = codec.dequeueOutputBuffer(info, if (end) 10_000 else 0)
            when {
                i == MediaCodec.INFO_TRY_AGAIN_LATER -> if (!end || ++waits > 300) return
                i == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    track = muxer.addTrack(codec.outputFormat)
                    if (audioIn >= 0) runCatching { audioOut = muxer.addTrack(audio.getTrackFormat(audioIn)) }
                    muxer.start()
                }
                i >= 0 -> {
                    val buf = codec.getOutputBuffer(i)!!
                    if (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0 && info.size > 0 && track >= 0) {
                        info.presentationTimeUs = frames++ * 1_000_000L / fps
                        muxer.writeSampleData(track, buf, info)
                    }
                    codec.releaseOutputBuffer(i, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return
                }
            }
        }
    }

    fun finish() {
        codec.signalEndOfInputStream()
        drain(true)
        if (audioOut >= 0) runCatching {
            audio.selectTrack(audioIn)
            val buf = ByteBuffer.allocate(1 shl 20)
            val ai = MediaCodec.BufferInfo()
            val endUs = frames * 1_000_000L / fps
            while (true) {
                val size = audio.readSampleData(buf, 0)
                if (size < 0 || audio.sampleTime > endUs) break
                val key = audio.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0
                ai.set(0, size, audio.sampleTime, if (key) MediaCodec.BUFFER_FLAG_KEY_FRAME else 0)
                muxer.writeSampleData(audioOut, buf, ai)
                audio.advance()
            }
        }
        runCatching { muxer.stop() }
        muxer.release(); codec.stop(); codec.release(); surface.release(); audio.release()
    }
}
