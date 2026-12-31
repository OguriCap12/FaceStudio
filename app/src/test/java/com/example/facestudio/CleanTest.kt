package com.example.facestudio

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CleanTest {
    private fun path(p: String) = Array(p.length) { i -> if (p[i] == 'D') floatArrayOf(10f * i, 5f * i) else null }

    @Test fun fastFaceFoundIn2Of3FramesIsKept() = assertTrue(clean(path("DD_DD_DD_D_DDD_DD_DD"), 7).all { it != null })

    @Test fun loneMistakeIsDropped() = assertTrue(clean(path("_________DD_________"), 7).all { it == null })

    @Test fun smoothingFollowsSpeedingUp() =
        assertEquals(36f, clean(Array<FloatArray?>(12) { i -> floatArrayOf(i * i.toFloat(), 0f) }, 7)[6]!![0], 1e-3f)

    @Test fun faceFadesInAndOut() {
        val a = clean(path("____DDDDDDDDDDDD____"), 7)
        assertTrue(fadeAt(a, 4) < .2 && fadeAt(a, 9) == 1.0 && fadeAt(a, 15) < .2)
    }
}
