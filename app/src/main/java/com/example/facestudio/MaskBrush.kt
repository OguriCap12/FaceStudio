package com.example.facestudio

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import androidx.compose.foundation.Image
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged

/**
 * The 512x512 photo with a touch brush on top. Painting writes white onto [mask] (512x512, black = keep);
 * the red overlay shows where. [mask] is drawn into directly, so the caller keeps it.
 */
@Composable
fun MaskBrush(photo: Bitmap, mask: Bitmap, brushPx: Float = 40f) {
    var version by remember { mutableIntStateOf(0) } // bump to redraw the overlay
    var side by remember { mutableIntStateOf(1) }
    val canvas = remember(mask) { Canvas(mask) }
    val white = remember { Paint().apply { color = android.graphics.Color.WHITE; strokeWidth = brushPx; strokeCap = Paint.Cap.ROUND; isAntiAlias = true } }
    val overlay = remember(mask, version) {
        val px = IntArray(512 * 512).also { mask.getPixels(it, 0, 512, 0, 0, 512, 512) }
        for (i in px.indices) px[i] = if ((px[i] and 0xFF) > 127) 0x88FF2D55.toInt() else 0
        Bitmap.createBitmap(px, 512, 512, Bitmap.Config.ARGB_8888)
    }
    Box(Modifier.fillMaxWidth().aspectRatio(1f).onSizeChanged { side = it.width }.pointerInput(mask) {
        detectDragGestures { change, drag ->
            val k = 512f / side
            val p = change.position
            canvas.drawLine((p.x - drag.x) * k, (p.y - drag.y) * k, p.x * k, p.y * k, white)
            version++
        }
    }) {
        Image(photo.asImageBitmap(), null, Modifier.fillMaxWidth().aspectRatio(1f))
        Image(overlay.asImageBitmap(), null, Modifier.fillMaxWidth().aspectRatio(1f))
    }
}

fun blankMask(): Bitmap = Bitmap.createBitmap(512, 512, Bitmap.Config.ARGB_8888).apply { eraseColor(android.graphics.Color.BLACK) }

fun maskIsEmpty(mask: Bitmap): Boolean {
    val px = IntArray(512 * 512).also { mask.getPixels(it, 0, 512, 0, 0, 512, 512) }
    return px.none { (it and 0xFF) > 127 }
}
