package com.example.facestudio

import android.app.*
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

/** What to render, and how far it has got. Shared by the screen and the service. */
object Job {
    var media: Uri? = null
    var people: List<Person> = emptyList()
    var faces: Map<Int, Bitmap> = emptyMap()
    var bg: Bitmap? = null
    var hue: Int? = null
    var progress by mutableFloatStateOf(0f)
    var busy by mutableStateOf(false)
    var status by mutableStateOf<String?>(null)
    @Volatile var visible = false
    @Volatile var bench = false // run the speed test instead of a render
    @Volatile var editPrompt: String? = null // set: edit Job.media with this prompt (FLUX) instead of a render
    @Volatile var last: Pair<Uri, Boolean>? = null // the newest saved result, for the "Open" button
    @Volatile var fastEdit: FastEdit? = null // set: photo edit with SD 1.5 instead of FLUX
    @Volatile var bestVideo = false // overnight Wan 2.2 instead of LTX
    @Volatile var videoFrames = 0 // with editPrompt: make a video of this many frames (LTX-Video) instead
}

/** Renders as a foreground service, so it keeps going while you use other apps or turn the screen off. */
class RenderService : Service() {
    private val nm by lazy { getSystemService(NotificationManager::class.java) }

    override fun onBind(i: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        nm.createNotificationChannel(NotificationChannel(CH, "Rendering", NotificationManager.IMPORTANCE_LOW))
        val type = if (Build.VERSION.SDK_INT >= 35) ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING
                   else ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        startForeground(ID, note(0), type)
        val wake = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "facestudio:render").apply { acquire(12 * 60 * 60 * 1000L) }
        Thread {
            if (Job.bench) { // speed test in the foreground service too, so switching apps does not stop it
                runCatching { speedTest(this) { Job.status = it } }.onFailure { Job.status = "Error in speed test: ${it.message ?: it.javaClass.simpleName}" }
                Job.busy = false; Job.bench = false
                if (wake.isHeld) wake.release()
                stopForeground(STOP_FOREGROUND_REMOVE)
                nm.notify(ID + 1, Notification.Builder(this, CH).setSmallIcon(R.drawable.ic_launcher_foreground)
                    .setContentTitle("Speed test done").setContentText("Open Face Studio to see the results")
                    .setAutoCancel(true).setContentIntent(open()).build())
                stopSelf(); return@Thread
            }
            var last = -1
            val r = try {
                Job.editPrompt?.let { prompt -> (if (Job.videoFrames > 0) ::photoToVideo else ::editPhotoAny)(this, Job.media!!, prompt, Job.videoFrames) { p ->
                    Job.progress = p
                    val pc = (p * 100).toInt()
                    if (pc != last) { last = pc; nm.notify(ID, note(pc)) }
                } } ?: generate(this, Job.media!!, Job.people, Job.faces, Job.bg, Job.hue) { p ->
                    Job.progress = p
                    val pc = (p * 100).toInt()
                    if (pc != last) { last = pc; nm.notify(ID, note(pc)) }
                }
            } catch (e: Throwable) { Result("Error: ${e.message ?: e.javaClass.simpleName}", null, false) }
            r.uri?.let { Job.last = it to r.video }
            Job.status = r.message; Job.busy = false; Job.editPrompt = null; Job.videoFrames = 0; Job.fastEdit = null
            if (wake.isHeld) wake.release()
            stopForeground(STOP_FOREGROUND_REMOVE)
            if (r.uri != null && Job.visible) openInGallery(this, r.uri, r.video) else done(r)
            stopSelf()
        }.start()
        return START_NOT_STICKY
    }

    // Android 15 stops media-processing jobs after 6 hours a day; end cleanly instead of crashing.
    override fun onTimeout(startId: Int, fgsType: Int) {
        Job.status = "Error: Android stopped the job after 6 hours. Try 2 s, or Fast mode."
        Job.busy = false
        stopForeground(STOP_FOREGROUND_REMOVE); stopSelf()
        android.os.Process.killProcess(android.os.Process.myPid()) // the native job cannot be interrupted midway
    }

    private fun open(): PendingIntent = PendingIntent.getActivity(this, 0,
        Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE)

    private fun note(pc: Int) = Notification.Builder(this, CH)
        .setSmallIcon(R.drawable.ic_launcher_foreground)
        .setContentTitle("Face Studio is rendering").setContentText("$pc%")
        .setProgress(100, pc, false).setOngoing(true).setOnlyAlertOnce(true)
        .setContentIntent(open()).build()

    private fun done(r: Result) {
        val tap = r.uri?.let {
            PendingIntent.getActivity(this, 1, Intent(Intent.ACTION_VIEW).setDataAndType(it, if (r.video) "video/mp4" else "image/png")
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), PendingIntent.FLAG_IMMUTABLE)
        } ?: open()
        nm.notify(ID + 1, Notification.Builder(this, CH)
            .setSmallIcon(R.drawable.ic_launcher_foreground)
            .setContentTitle(if (r.uri != null) "Your ${if (r.video) "video" else "photo"} is ready" else "Render failed")
            .setContentText(if (r.uri != null) "Tap to open it in Photos" else r.message)
            .setAutoCancel(true).setContentIntent(tap).build())
    }

    companion object {
        private const val CH = "render"
        private const val ID = 7
        fun start(ctx: Context) = ctx.startForegroundService(Intent(ctx, RenderService::class.java))
    }
}

class FastEdit(val strength: Float, val steps: Int, val mask: android.graphics.Bitmap?)
