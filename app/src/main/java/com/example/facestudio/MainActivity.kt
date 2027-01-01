package com.example.facestudio

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Bundle
import android.os.Build
import android.Manifest
import androidx.activity.result.contract.ActivityResultContracts
import android.provider.MediaStore
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import kotlin.math.abs
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.opencv.android.OpenCVLoader
import java.io.File

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        OpenCVLoader.initLocal()
        enableEdgeToEdge()
        lastExit()?.let { Job.status = it }
        setContent { MaterialTheme(colorScheme = darkColorScheme(background = Bg, surface = Bg)) { Studio() } }
    }
    /** Why the app closed last time, if it crashed or was killed for memory (shown once), so the user can send it. */
    private fun lastExit(): String? {
        if (Build.VERSION.SDK_INT < 30) return null
        val e = (getSystemService(ACTIVITY_SERVICE) as android.app.ActivityManager)
            .getHistoricalProcessExitReasons(packageName, 0, 1).firstOrNull() ?: return null
        val prefs = getSharedPreferences("exit", MODE_PRIVATE)
        if (e.timestamp <= prefs.getLong("seen", 0)) return null
        prefs.edit().putLong("seen", e.timestamp).apply()
        val why = when (e.reason) {
            android.app.ApplicationExitInfo.REASON_CRASH_NATIVE -> "native crash"
            android.app.ApplicationExitInfo.REASON_CRASH -> "crash"
            android.app.ApplicationExitInfo.REASON_LOW_MEMORY -> "out of memory"
            android.app.ApplicationExitInfo.REASON_SIGNALED -> "killed (signal ${e.status}, often out of memory)"
            else -> return null
        }
        return "Last time the app closed: $why. ${e.description ?: ""} (screenshot this for Claude)"
    }
    override fun onResume() { super.onResume(); Job.visible = true }
    override fun onPause() { Job.visible = false; super.onPause() }
}

private val Bg = Color(0xFF0E0B16)
private val CardBg = Color(0xFF1A1626)
private val Muted = Color(0xFF9A93AD)
private val Accent = Brush.linearGradient(listOf(Color(0xFF7C3AED), Color(0xFFEC4899)))
private val Presets = listOf(0f, 15f, 30f, 60f, 90f, 120f, 150f, 170f)

@Composable
fun Studio() {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var media by remember { mutableStateOf<Uri?>(null) }
    var mediaThumb by remember { mutableStateOf<Bitmap?>(null) }
    var isVideo by remember { mutableStateOf(false) }
    var people by remember { mutableStateOf<List<Person>>(emptyList()) }
    val faces = remember { mutableStateMapOf<Int, Bitmap>() }
    var scanning by remember { mutableStateOf(false) }
    var pickingFor by remember { mutableIntStateOf(-1) }
    var bg by remember { mutableStateOf<Bitmap?>(null) }
    var recolor by remember { mutableStateOf(false) }
    var hue by remember { mutableFloatStateOf(120f) }
    val progress = Job.progress
    val busy = Job.busy
    val status = Job.status
    val askNotify = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { }

    val pickMedia = rememberLauncherForActivityResult(PickVisualMedia()) { u ->
        if (u != null) {
            media = u; Job.status = null
            isVideo = ctx.contentResolver.getType(u)?.startsWith("video") == true
            mediaThumb = runCatching {
                if (isVideo) ctx.contentResolver.loadThumbnail(u, android.util.Size(256, 256), null) else loadBitmap(ctx, u)
            }.getOrNull()
            people = emptyList(); faces.clear(); scanning = true
            val video = isVideo
            scope.launch(Dispatchers.Default) {
                val found = runCatching {
                    Engine(ctx).use { e -> if (video) e.scanVideo(ctx, u) else e.scan(e.shrink(loadBitmap(ctx, u), 1600)) }
                }.onFailure { Job.status = "Error while finding faces: ${it.message ?: it.javaClass.simpleName}" }
                    .getOrDefault(emptyList())
                people = found.take(MAX_FACES); scanning = false
            }
        }
    }
    val pickFace = rememberLauncherForActivityResult(PickVisualMedia()) { u ->
        val k = pickingFor
        if (u != null && k >= 0) faces[k] = loadBitmap(ctx, u)
    }
    val pickBg = rememberLauncherForActivityResult(PickVisualMedia()) { it?.let { u -> bg = loadBitmap(ctx, u) } }
    val img = PickVisualMediaRequest(PickVisualMedia.ImageOnly)
    var editPic by remember { mutableStateOf<Uri?>(null) }
    var editThumb by remember { mutableStateOf<Bitmap?>(null) }
    var editSquare by remember { mutableStateOf<Bitmap?>(null) } // 512x512 crop the fast editor and brush use
    var editMask by remember { mutableStateOf(blankMask()) }
    var editFast by remember { mutableStateOf(true) }
    var editStrength by remember { mutableFloatStateOf(0.7f) }
    var editSteps by remember { mutableIntStateOf(15) }
    var prompt by remember { mutableStateOf("") }
    var vidPic by remember { mutableStateOf<Uri?>(null) }
    var vidThumb by remember { mutableStateOf<Bitmap?>(null) }
    var vidPrompt by remember { mutableStateOf("") }
    var vidFrames by remember { mutableIntStateOf(25) }
    var helping by remember { mutableStateOf<String?>(null) } // prompt helper status, null when idle
    val main = remember { android.os.Handler(android.os.Looper.getMainLooper()) }
    val pickVid = rememberLauncherForActivityResult(PickVisualMedia()) { u ->
        if (u != null) { vidPic = u; vidThumb = runCatching { loadBitmap(ctx, u) }.getOrNull(); Job.status = null }
    }
    val pickEdit = rememberLauncherForActivityResult(PickVisualMedia()) { u ->
        if (u != null) { editPic = u; editThumb = runCatching { loadBitmap(ctx, u) }.getOrNull(); Job.status = null
            editSquare = editThumb?.let { square512(it) }; editMask = blankMask() }
    }

    Column(Modifier.fillMaxSize().background(Bg).statusBarsPadding().navigationBarsPadding()
        .verticalScroll(rememberScrollState()).padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)) {
        Text("Face Studio", fontSize = 34.sp, fontWeight = FontWeight.Black,
            style = TextStyle(brush = Accent))
        Text("Swap faces with AI, change backgrounds and outfit colors. Everything runs on your phone.",
            color = Muted, fontSize = 14.sp)
        Spacer(Modifier.height(4.dp))

        Step(1, "Your video or photo", if (media == null) "Video up to $MAX_SECONDS s, or any photo"
            else if (isVideo) "Video ready" else "Photo ready", media != null, mediaThumb, required = true) {
            pickMedia.launch(PickVisualMediaRequest(PickVisualMedia.ImageAndVideo))
        }
        Panel {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Badge(2, faces.isNotEmpty())
                Column(Modifier.weight(1f).padding(horizontal = 14.dp)) {
                    Text("New faces", color = Color.White, fontWeight = FontWeight.SemiBold, fontSize = 16.sp)
                    Text(when {
                        media == null -> "Optional · pick a video or photo first"
                        scanning -> "Finding people…"
                        people.isEmpty() -> "No faces found"
                        else -> "${people.size} ${if (people.size == 1) "person" else "people"} found · tap one to give them a new face (use a sharp, front-facing photo)"
                    }, color = Muted, fontSize = 13.sp)
                }
                if (scanning) CircularProgressIndicator(Modifier.size(22.dp), color = Color(0xFFEC4899), strokeWidth = 2.5.dp)
            }
            people.forEachIndexed { k, p ->
                Spacer(Modifier.height(12.dp))
                Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(Color(0xFF231E31))
                    .clickable { pickingFor = k; pickFace.launch(img) }.padding(10.dp),
                    verticalAlignment = Alignment.CenterVertically) {
                    Image(p.thumb.asImageBitmap(), null, Modifier.size(52.dp).clip(CircleShape), contentScale = ContentScale.Crop)
                    Text("  →  ", color = Muted, fontSize = 18.sp)
                    val f = faces[k]
                    if (f != null) Image(f.asImageBitmap(), null, Modifier.size(52.dp).clip(CircleShape)
                        .border(2.dp, Accent, CircleShape), contentScale = ContentScale.Crop)
                    else Box(Modifier.size(52.dp).clip(CircleShape).background(Color(0xFF2A2438)), contentAlignment = Alignment.Center) {
                        Text("+", color = Muted, fontSize = 22.sp)
                    }
                    Text("  Person ${k + 1}", color = Color.White, modifier = Modifier.weight(1f))
                    if (f != null) Text("×", color = Muted, fontSize = 20.sp,
                        modifier = Modifier.clip(CircleShape).clickable { faces.remove(k) }.padding(horizontal = 10.dp))
                }
            }
        }
        Step(3, "New background", if (bg == null) "Optional · replaces everything behind you" else "Background set · tap to change",
            bg != null, bg, onClear = { bg = null }) { pickBg.launch(img) }

        Panel {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Badge(4, recolor)
                Column(Modifier.weight(1f).padding(horizontal = 14.dp)) {
                    Text("Outfit color", color = Color.White, fontWeight = FontWeight.SemiBold, fontSize = 16.sp)
                    Text(if (recolor) "Pick a color below" else "Optional · recolor your clothes", color = Muted, fontSize = 13.sp)
                }
                Switch(recolor, { recolor = it }, colors = SwitchDefaults.colors(
                    checkedTrackColor = Color(0xFF7C3AED), checkedThumbColor = Color.White))
            }
            if (recolor) {
                Spacer(Modifier.height(14.dp))
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Presets.forEach { h ->
                        val sel = abs(h - hue) < 3f
                        Box(Modifier.size(32.dp).clip(CircleShape).background(Color.hsv(h * 2f, .8f, .9f))
                            .border(if (sel) 3.dp else 0.dp, Color.White, CircleShape).clickable { hue = h })
                    }
                }
                Slider(hue, { hue = it }, valueRange = 0f..179f, colors = SliderDefaults.colors(
                    thumbColor = Color.hsv(hue * 2f, .8f, .9f), activeTrackColor = Color.hsv(hue * 2f, .8f, .9f)))
            }
        }

        Spacer(Modifier.height(4.dp))
        val ready = media != null && !busy && !scanning
        Box(Modifier.fillMaxWidth().height(58.dp).clip(RoundedCornerShape(18.dp))
            .background(if (ready) Accent else Brush.linearGradient(listOf(CardBg, CardBg)))
            .clickable(enabled = ready) {
                if (Build.VERSION.SDK_INT >= 33) askNotify.launch(Manifest.permission.POST_NOTIFICATIONS)
                Job.media = media; Job.people = people; Job.faces = faces.toMap(); Job.bg = bg
                Job.hue = if (recolor) hue.toInt() else null
                Job.busy = true; Job.progress = 0f; Job.status = null
                RenderService.start(ctx)
            }, contentAlignment = Alignment.Center) {
            Text(if (busy) "Working… ${(progress * 100).toInt()}%" else "✨  Generate",
                color = if (ready || busy) Color.White else Muted, fontWeight = FontWeight.Bold, fontSize = 17.sp)
        }
        if (busy) Text("You can leave the app — it keeps rendering. Progress is in your notifications.",
            color = Muted, fontSize = 13.sp)
        if (busy) status?.let { Text(it, color = Muted, fontSize = 13.sp) }
        if (busy) LinearProgressIndicator(progress = { progress }, Modifier.fillMaxWidth().height(6.dp).clip(CircleShape),
            color = Color(0xFFEC4899), trackColor = CardBg)
        if (busy) StopButton()
        if (!busy && !scanning) Text("⏱  Speed test (about 4 min)", color = Muted, fontSize = 14.sp,
            modifier = Modifier.clickable {
                if (Build.VERSION.SDK_INT >= 33) askNotify.launch(Manifest.permission.POST_NOTIFICATIONS)
                Job.bench = true; Job.busy = true; Job.progress = 0f; Job.status = "Starting the speed test…"
                RenderService.start(ctx)
            }.padding(8.dp))
        Spacer(Modifier.height(10.dp))
        Text("Edit a photo with words", color = Color.White, fontWeight = FontWeight.Bold, fontSize = 20.sp)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(true to "⚡ Fast", false to "🐢 Best").forEach { (f, label) ->
                Box(Modifier.clip(RoundedCornerShape(12.dp))
                    .background(if (editFast == f) Accent else Brush.linearGradient(listOf(CardBg, CardBg)))
                    .clickable { editFast = f }.padding(horizontal = 18.dp, vertical = 10.dp)) {
                    Text(label, color = Color.White, fontWeight = FontWeight.SemiBold)
                }
            }
        }
        Text(if (editFast) "Fast: Stable Diffusion 1.5, square 512×512, about 1–3 min (not measured yet). Paint over the part to change, or leave it blank to change the whole photo. First time downloads about 1.8 GB."
             else "Best: FLUX.2 klein, up to 512 px, keeps your photo's shape, follows prompts much better. About 10 min (estimate). First time downloads about 5.2 GB.",
            color = Muted, fontSize = 13.sp)
        Step(5, "Photo to edit", if (editPic == null) "Tap to pick a photo" else "Photo ready · tap to change",
            editPic != null, editThumb) { pickEdit.launch(img) }
        if (editFast) editSquare?.let { sq ->
            MaskBrush(sq, editMask)
            Box(Modifier.clip(RoundedCornerShape(12.dp)).background(CardBg).clickable { editMask = blankMask() }
                .padding(horizontal = 16.dp, vertical = 10.dp)) { Text("🧽  Clear brush", color = Color.White) }
            Text("Strength ${"%.1f".format(editStrength)} (low = small change, high = big change)", color = Muted, fontSize = 13.sp)
            Slider(editStrength, { editStrength = (it * 10).toInt() / 10f }, valueRange = 0.1f..1f)
            Text("Steps $editSteps (more = cleaner, slower)", color = Muted, fontSize = 13.sp)
            Slider(editSteps.toFloat(), { editSteps = it.toInt() }, valueRange = 10f..30f, steps = 19)
        }
        OutlinedTextField(prompt, { prompt = it }, Modifier.fillMaxWidth(), placeholder = { Text(if (editFast) "e.g. a bright red t-shirt" else "e.g. make her stand up, sunny day") },
            colors = OutlinedTextFieldDefaults.colors(focusedTextColor = Color.White, unfocusedTextColor = Color.White,
                focusedBorderColor = Color(0xFFEC4899), unfocusedBorderColor = Color(0xFF2A2438)))
        Box(Modifier.clip(RoundedCornerShape(12.dp)).background(CardBg)
            .clickable(enabled = prompt.isNotBlank() && helping?.startsWith("Error") != false && !busy) {
                helping = "Starting…"
                val idea = prompt
                Thread {
                    val r = runCatching { improvePrompt(ctx, idea, false) { helping = it } }
                    main.post { r.onSuccess { if (it.isNotBlank()) prompt = it }
                        helping = r.exceptionOrNull()?.let { "Error: ${it.message ?: it.javaClass.simpleName}" } }
                }.start()
            }.padding(horizontal = 16.dp, vertical = 10.dp)) {
            Text("✨  Improve my prompt", color = Color.White, fontWeight = FontWeight.SemiBold)
        }
        val canEdit = editPic != null && prompt.isNotBlank() && !busy && !scanning
        Box(Modifier.fillMaxWidth().height(58.dp).clip(RoundedCornerShape(18.dp))
            .background(if (canEdit) Accent else Brush.linearGradient(listOf(CardBg, CardBg)))
            .clickable(enabled = canEdit) {
                if (Build.VERSION.SDK_INT >= 33) askNotify.launch(Manifest.permission.POST_NOTIFICATIONS)
                Job.media = editPic; Job.editPrompt = prompt.trim()
                Job.fastEdit = if (editFast) FastEdit(editStrength, editSteps, editMask.takeUnless { maskIsEmpty(it) }?.copy(Bitmap.Config.ARGB_8888, false)) else null
                Job.busy = true; Job.progress = 0f; Job.status = "Starting…"
                RenderService.start(ctx)
            }, contentAlignment = Alignment.Center) {
            Text("🪄  Edit photo", color = if (canEdit) Color.White else Muted, fontWeight = FontWeight.Bold, fontSize = 17.sp)
        }
        Spacer(Modifier.height(10.dp))
        Text("Photo to video", color = Color.White, fontWeight = FontWeight.Bold, fontSize = 20.sp)
        Text("Pick a photo, write what should happen. 512×320, 24 fps. Runs on the main processor in the background; try 1 s first to see your speed. First time downloads about 6.7 GB.",
            color = Muted, fontSize = 13.sp)
        Step(6, "Start photo", if (vidPic == null) "Tap to pick a photo" else "Photo ready · tap to change",
            vidPic != null, vidThumb) { pickVid.launch(img) }
        OutlinedTextField(vidPrompt, { vidPrompt = it }, Modifier.fillMaxWidth().heightIn(min = 110.dp),
            placeholder = { Text("Describe the action, camera and light, e.g. The girl stands up from the bench and runs along the path, camera follows her, sunny afternoon") },
            colors = OutlinedTextFieldDefaults.colors(focusedTextColor = Color.White, unfocusedTextColor = Color.White,
                focusedBorderColor = Color(0xFFEC4899), unfocusedBorderColor = Color(0xFF2A2438)))
        Box(Modifier.clip(RoundedCornerShape(12.dp)).background(CardBg)
            .clickable(enabled = vidPrompt.isNotBlank() && helping?.startsWith("Error") != false && !busy) {
                helping = "Starting…"
                val idea = vidPrompt
                Thread {
                    val r = runCatching { improvePrompt(ctx, idea, true) { helping = it } }
                    main.post { r.onSuccess { if (it.isNotBlank()) vidPrompt = it }
                        helping = r.exceptionOrNull()?.let { "Error: ${it.message ?: it.javaClass.simpleName}" } }
                }.start()
            }.padding(horizontal = 16.dp, vertical = 10.dp)) {
            Text("✨  Improve my prompt", color = Color.White, fontWeight = FontWeight.SemiBold)
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(25 to "1 s", 49 to "2 s", 121 to "5 s").forEach { (n, label) ->
                Box(Modifier.clip(RoundedCornerShape(12.dp))
                    .background(if (vidFrames == n) Accent else Brush.linearGradient(listOf(CardBg, CardBg)))
                    .clickable { vidFrames = n }.padding(horizontal = 18.dp, vertical = 10.dp)) {
                    Text(label, color = Color.White, fontWeight = FontWeight.SemiBold)
                }
            }
        }
        val canVid = vidPic != null && vidPrompt.isNotBlank() && !busy && !scanning
        Box(Modifier.fillMaxWidth().height(58.dp).clip(RoundedCornerShape(18.dp))
            .background(if (canVid) Accent else Brush.linearGradient(listOf(CardBg, CardBg)))
            .clickable(enabled = canVid) {
                if (Build.VERSION.SDK_INT >= 33) askNotify.launch(Manifest.permission.POST_NOTIFICATIONS)
                Job.media = vidPic; Job.editPrompt = vidPrompt.trim(); Job.videoFrames = vidFrames
                keepAwake(ctx)
                Job.busy = true; Job.progress = 0f; Job.status = "Starting…"
                RenderService.start(ctx)
            }, contentAlignment = Alignment.Center) {
            Text("🎬  Make video", color = if (canVid) Color.White else Muted, fontWeight = FontWeight.Bold, fontSize = 17.sp)
        }
        status?.takeIf { !busy && !scanning }?.let { s ->
            val err = s.startsWith("Error") || s.startsWith("No face")
            Text(s, color = if (err) Color(0xFFFF8A8A) else Color(0xFF7CE3A1), fontSize = 14.sp,
                modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp))
                    .background(if (err) Color(0x33FF5A5A) else Color(0x3328C76F)).padding(14.dp))
        }
        helping?.let { Text("✨ $it", color = Muted, fontSize = 13.sp) }
        if (busy) { // also down here, next to the photo and video sections
            status?.let { Text(it, color = Muted, fontSize = 13.sp) }
            LinearProgressIndicator(progress = { progress }, Modifier.fillMaxWidth().height(6.dp).clip(CircleShape),
                color = Color(0xFFEC4899), trackColor = CardBg)
            StopButton()
        }
        Job.last?.takeIf { !busy }?.let { (uri, video) ->
            Box(Modifier.fillMaxWidth().height(52.dp).clip(RoundedCornerShape(16.dp)).background(CardBg)
                .clickable { openInGallery(ctx, uri, video) }, contentAlignment = Alignment.Center) {
                Text("📂  Open my last result", color = Color.White, fontWeight = FontWeight.SemiBold)
            }
        }
    }
}

@Composable
private fun Panel(content: @Composable ColumnScope.() -> Unit) =
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(CardBg).padding(16.dp), content = content)

@Composable
private fun Badge(n: Int, done: Boolean) =
    Box(Modifier.size(34.dp).clip(CircleShape)
        .background(if (done) Accent else Brush.linearGradient(listOf(Color(0xFF2A2438), Color(0xFF2A2438)))),
        contentAlignment = Alignment.Center) {
        Text(if (done) "✓" else "$n", color = Color.White, fontWeight = FontWeight.Bold)
    }

@Composable
private fun Step(n: Int, title: String, sub: String, done: Boolean, thumb: Bitmap?, required: Boolean = false,
                 onClear: (() -> Unit)? = null, onClick: () -> Unit) {
    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(CardBg)
        .then(if (done) Modifier.border(1.5.dp, Accent, RoundedCornerShape(20.dp)) else Modifier)
        .clickable(onClick = onClick).padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
        Badge(n, done)
        Column(Modifier.weight(1f).padding(horizontal = 14.dp)) {
            Text(title + if (required) "" else "", color = Color.White, fontWeight = FontWeight.SemiBold, fontSize = 16.sp)
            Text(sub, color = Muted, fontSize = 13.sp)
        }
        if (thumb != null) {
            Box {
                Image(thumb.asImageBitmap(), null, Modifier.size(56.dp).clip(RoundedCornerShape(12.dp)),
                    contentScale = ContentScale.Crop)
                onClear?.let {
                    Box(Modifier.align(Alignment.TopEnd).offset(6.dp, (-6).dp).size(22.dp).clip(CircleShape)
                        .background(Color(0xFF2A2438)).clickable(onClick = it), contentAlignment = Alignment.Center) {
                        Text("×", color = Color.White, fontSize = 14.sp)
                    }
                }
            }
        } else Text("+", color = Muted, fontSize = 26.sp)
    }
}

class Result(val message: String, val uri: Uri?, val video: Boolean)

fun generate(ctx: Context, media: Uri, people: List<Person>, faces: Map<Int, Bitmap>, bg: Bitmap?, hue: Int?,
             onProgress: (Float) -> Unit): Result {
    val isVideo = ctx.contentResolver.getType(media)?.startsWith("video") == true
    ensureAi(ctx) { f -> Job.status = "Downloading the AI models (about 1.2 GB, only the first time)… ${(f * 100).toInt()}%"; onProgress(f) }
    Job.status = null; onProgress(0f)
    Engine(ctx, video = isVideo).use { eng ->
        val sources = faces.mapValues { (k, b) -> eng.makeSource(b) ?: return Result("No face found in the photo for Person ${k + 1}", null, false) }
        run {
            eng.startTracks(people, sources)
            val bgMat = bg?.let { eng.toRgb(it) }
            return if (isVideo) {
                Result("Done! Saved to Gallery (DCIM/FaceStudio) 🎉", save(ctx, eng.processVideo(ctx, media, bgMat, hue, onProgress), true), true)
            } else {
                val out = eng.process(eng.shrink(loadBitmap(ctx, media), 1600), bgMat, hue)
                val f = File(ctx.cacheDir, "faceStudio_${System.currentTimeMillis()}.png")
                f.outputStream().use { out.compress(Bitmap.CompressFormat.PNG, 100, it) }
                Result("Done! Saved to Gallery (DCIM/FaceStudio) 🎉", save(ctx, f, false), false)
            }
        }
    }
}

/** Photo + prompt edit with FLUX.2 klein. Progress: download first, then the 4 steps (step counter from the status). */
fun editPhoto(ctx: Context, media: Uri, prompt: String, onProgress: (Float) -> Unit): Result {
    Job.fastEdit?.let { fe -> return fastEditPhoto(ctx, media, prompt, fe, onProgress) }
    val dir = ensureKlein(ctx) { f -> Job.status = "Downloading the photo editing AI (about 5.2 GB, only the first time)… ${(f * 100).toInt()}%"; onProgress(f) }
    onProgress(0f)
    val t0 = System.currentTimeMillis()
    val ticker = Thread { // the engine reports no steps: show elapsed time
        try { while (true) { editTick(t0, onProgress); Thread.sleep(3_000) } }
        catch (_: InterruptedException) {}
    }.apply { start() }
    val out = try { kleinEdit(dir, loadBitmap(ctx, media), prompt) } finally { ticker.interrupt() }
    val f = File(ctx.cacheDir, "faceStudioEdit_${System.currentTimeMillis()}.png")
    f.outputStream().use { out.compress(Bitmap.CompressFormat.PNG, 100, it) }
    return Result("Done! Saved to Gallery (DCIM/FaceStudio) 🎉", save(ctx, f, false), false)
}

/** Shows real sampling steps, then "finishing" while the picture is decoded. */
fun editTick(t0: Long, onProgress: (Float) -> Unit) {
    val s = (System.currentTimeMillis() - t0) / 1000
    val p = runCatching { KleinNative.progress() }.getOrDefault(0); val step = p / 1000; val steps = p % 1000 // 0 until the engine library is loaded
    val time = "${s / 60} min ${s % 60} s"
    when {
        steps == 0 -> { Job.status = "Reading your photo and prompt… $time"; onProgress(.02f) }
        step < steps -> { Job.status = "Editing: step $step of $steps… $time"; onProgress(.05f + .85f * step / steps) }
        else -> { Job.status = "Finishing the picture… $time"; onProgress(.95f) }
    }
}

/** The fast editor: SD 1.5 img2img / inpainting at 512x512. */
fun fastEditPhoto(ctx: Context, media: Uri, prompt: String, fe: FastEdit, onProgress: (Float) -> Unit): Result {
    val dir = ensureSd15(ctx) { f -> Job.status = "Downloading the fast editor (about 1.8 GB, only the first time)… ${(f * 100).toInt()}%"; onProgress(f) }
    val t0 = System.currentTimeMillis()
    val ticker = Thread {
        try { while (true) { editTick(t0, onProgress); Thread.sleep(3_000) } }
        catch (_: InterruptedException) {}
    }.apply { start() }
    val out = try { sd15Edit(dir, loadBitmap(ctx, media), fe.mask, prompt, fe.strength, fe.steps) } finally { ticker.interrupt() }
    val f = File(ctx.cacheDir, "faceStudioEdit_${System.currentTimeMillis()}.png")
    f.outputStream().use { out.compress(Bitmap.CompressFormat.PNG, 100, it) }
    return Result("Done! Saved to Gallery (DCIM/FaceStudio) 🎉", save(ctx, f, false), false)
}

fun editPhotoAny(ctx: Context, media: Uri, prompt: String, frames: Int, onProgress: (Float) -> Unit) = editPhoto(ctx, media, prompt, onProgress)

/** Photo + prompt -> video with LTX-Video on the GPU. */
fun photoToVideo(ctx: Context, media: Uri, prompt: String, frames: Int, onProgress: (Float) -> Unit): Result {
    val dir = ensureLtx(ctx) { f -> Job.status = "Downloading the video AI (about 6.7 GB, only the first time)… ${(f * 100).toInt()}%"; onProgress(f) }
    // Small video models follow long, concrete prompts much better: expand short ideas with the local prompt helper.
    val full = if (prompt.split(Regex("\\s+")).size < 25) runCatching { improvePrompt(ctx, prompt, true) { Job.status = it } }.getOrDefault(prompt).ifBlank { prompt } else prompt
    val f = ltxVideo(ctx, dir, loadBitmap(ctx, media), media, full, frames) { s, p -> Job.status = s; onProgress(p) }
    return Result("Done! Saved to Gallery (DCIM/FaceStudio) 🎉", save(ctx, f, true), true)
}

fun loadBitmap(ctx: Context, uri: Uri): Bitmap =
    ImageDecoder.decodeBitmap(ImageDecoder.createSource(ctx.contentResolver, uri)) { d, _, _ ->
        d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
    }.copy(Bitmap.Config.ARGB_8888, false)

/** Ends the running job. The AI engines cannot be interrupted mid-run, so this ends the app's process; nothing is saved. */
@Composable
fun StopButton() {
    val ctx = LocalContext.current
    Box(Modifier.clip(RoundedCornerShape(12.dp)).background(Color(0x33FF5A5A)).clickable {
        ctx.stopService(android.content.Intent(ctx, RenderService::class.java))
        android.os.Process.killProcess(android.os.Process.myPid())
    }.padding(horizontal = 16.dp, vertical = 10.dp)) { Text("⏹  Stop", color = Color(0xFFFF8A8A), fontWeight = FontWeight.SemiBold) }
}

/** Asks Android (and OnePlus battery saving) not to stop the overnight job. */
fun keepAwake(ctx: Context) {
    val pm = ctx.getSystemService(android.os.PowerManager::class.java)
    if (!pm.isIgnoringBatteryOptimizations(ctx.packageName)) runCatching {
        ctx.startActivity(android.content.Intent(android.provider.Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
            Uri.parse("package:${ctx.packageName}")).addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK))
    }
}

/** Downloads the prompt helper once (about 1 GB), then expands [idea]. Call off the main thread. */
fun improvePrompt(ctx: Context, idea: String, video: Boolean, onStatus: (String) -> Unit): String {
    val dir = File(ctx.filesDir, "helper").apply { mkdirs() }
    if (!File(dir, HELPER_FILE).exists())
        download(dir, mapOf(HELPER_FILE to HELPER_URL)) { onStatus("Downloading the prompt helper (about 1 GB, only the first time)… ${(it * 100).toInt()}%") }
    onStatus("Writing a better prompt…")
    return expandPrompt(File(dir, HELPER_FILE), ctx.cacheDir, idea, video)
}

/** Opens the finished file in the phone's Photos/Gallery app. */
fun openInGallery(ctx: Context, uri: Uri, video: Boolean) {
    val i = android.content.Intent(android.content.Intent.ACTION_VIEW).setDataAndType(uri, if (video) "video/mp4" else "image/png")
        .addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION or android.content.Intent.FLAG_ACTIVITY_NEW_TASK)
    runCatching { ctx.startActivity(i) }
}

fun save(ctx: Context, file: File, video: Boolean): Uri {
    val values = ContentValues().apply {
        put(MediaStore.MediaColumns.DISPLAY_NAME, file.name)
        put(MediaStore.MediaColumns.MIME_TYPE, if (video) "video/mp4" else "image/png")
        // DCIM + date taken: shows at the top of the Gallery's main photo list, not only under Albums.
        put(MediaStore.MediaColumns.RELATIVE_PATH, "DCIM/FaceStudio")
        put(MediaStore.MediaColumns.DATE_TAKEN, System.currentTimeMillis())
    }
    val col = if (video) MediaStore.Video.Media.EXTERNAL_CONTENT_URI else MediaStore.Images.Media.EXTERNAL_CONTENT_URI
    val uri = ctx.contentResolver.insert(col, values)!!
    ctx.contentResolver.openOutputStream(uri)!!.use { o -> file.inputStream().use { it.copyTo(o) } }
    file.delete()
    return uri
}
