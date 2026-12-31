package com.example.facestudio

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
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
        setContent { MaterialTheme(colorScheme = darkColorScheme()) { Surface { Studio() } } }
    }
}

@Composable
fun Studio() {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var media by remember { mutableStateOf<Uri?>(null) }
    var face by remember { mutableStateOf<Bitmap?>(null) }
    var bg by remember { mutableStateOf<Bitmap?>(null) }
    var recolor by remember { mutableStateOf(false) }
    var hue by remember { mutableFloatStateOf(100f) }
    var progress by remember { mutableFloatStateOf(0f) }
    var busy by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("Pick a video (up to 5 s) or a photo") }

    val pickMedia = rememberLauncherForActivityResult(PickVisualMedia()) { media = it }
    val pickFace = rememberLauncherForActivityResult(PickVisualMedia()) { it?.let { u -> face = loadBitmap(ctx, u) } }
    val pickBg = rememberLauncherForActivityResult(PickVisualMedia()) { it?.let { u -> bg = loadBitmap(ctx, u) } }
    val img = PickVisualMediaRequest(PickVisualMedia.ImageOnly)

    Column(Modifier.fillMaxSize().padding(16.dp).verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Face Studio", style = MaterialTheme.typography.headlineMedium)
        Button({ pickMedia.launch(PickVisualMediaRequest(PickVisualMedia.ImageAndVideo)) }) {
            Text(if (media == null) "1. Pick video or photo" else "✓ Media picked")
        }
        Button({ pickFace.launch(img) }) { Text(if (face == null) "2. Character face (optional)" else "✓ Face set") }
        face?.let { Image(it.asImageBitmap(), null, Modifier.size(96.dp)) }
        Button({ pickBg.launch(img) }) { Text(if (bg == null) "3. New background (optional)" else "✓ Background set") }
        bg?.let { Image(it.asImageBitmap(), null, Modifier.size(96.dp)) }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Switch(recolor, { recolor = it }); Text("  Change clothes color")
        }
        if (recolor) {
            Slider(hue, { hue = it }, valueRange = 0f..179f)
            Box(Modifier.size(40.dp).background(Color.hsv(hue * 2f, 0.8f, 0.9f)))
        }
        Button(enabled = media != null && !busy, onClick = {
            busy = true; progress = 0f; status = "Working…"
            scope.launch(Dispatchers.Default) {
                status = try { generate(ctx, media!!, face, bg, if (recolor) hue.toInt() else null) { progress = it } }
                         catch (e: Exception) { "Error: ${e.message}" }
                busy = false
            }
        }) { Text("Generate") }
        if (busy) LinearProgressIndicator(progress = { progress }, modifier = Modifier.fillMaxWidth())
        Text(status)
    }
}

fun generate(ctx: Context, media: Uri, face: Bitmap?, bg: Bitmap?, hue: Int?, onProgress: (Float) -> Unit): String {
    Engine(ctx).use { eng ->
        if (face != null && !eng.setFace(face)) return "No face found in the character image"
        val bgMat = bg?.let { eng.toRgb(it) }
        val isVideo = ctx.contentResolver.getType(media)?.startsWith("video") == true
        return if (isVideo) {
            save(ctx, eng.processVideo(ctx, media, bgMat, hue, onProgress), true)
            "Done! Saved to Movies/FaceStudio"
        } else {
            val out = eng.process(eng.shrink(loadBitmap(ctx, media), 1600), bgMat, hue)
            val f = File(ctx.cacheDir, "faceStudio_${System.currentTimeMillis()}.png")
            f.outputStream().use { out.compress(Bitmap.CompressFormat.PNG, 100, it) }
            save(ctx, f, false)
            "Done! Saved to Pictures/FaceStudio"
        }
    }
}

fun loadBitmap(ctx: Context, uri: Uri): Bitmap =
    ImageDecoder.decodeBitmap(ImageDecoder.createSource(ctx.contentResolver, uri)) { d, _, _ ->
        d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
    }.copy(Bitmap.Config.ARGB_8888, false)

fun save(ctx: Context, file: File, video: Boolean) {
    val values = ContentValues().apply {
        put(MediaStore.MediaColumns.DISPLAY_NAME, file.name)
        put(MediaStore.MediaColumns.MIME_TYPE, if (video) "video/mp4" else "image/png")
        put(MediaStore.MediaColumns.RELATIVE_PATH, if (video) "Movies/FaceStudio" else "Pictures/FaceStudio")
    }
    val col = if (video) MediaStore.Video.Media.EXTERNAL_CONTENT_URI else MediaStore.Images.Media.EXTERNAL_CONTENT_URI
    val uri = ctx.contentResolver.insert(col, values)!!
    ctx.contentResolver.openOutputStream(uri)!!.use { o -> file.inputStream().use { it.copyTo(o) } }
}
