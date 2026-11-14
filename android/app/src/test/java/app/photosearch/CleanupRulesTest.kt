package app.photosearch

import app.photosearch.cleanup.CleanupDetector
import app.photosearch.cleanup.CleanupKind
import app.photosearch.cleanup.CleanupStats
import app.photosearch.cleanup.PixelStats
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class CleanupRulesTest {
    private fun stats(edgeRatio: Float?, x: Float? = edgeRatio, y: Float? = edgeRatio, edgeN: Int = 500, luma: Float = 120f, p999: Float = 250f) =
        CleanupStats(edgeRatio = edgeRatio, edgeRatioX = x, edgeRatioY = y, edgeN = edgeN, lumaMean = luma, p999 = p999)

    @Test fun blurRules() {
        assertNull("sharp", CleanupDetector.blurry(stats(2.0f)))
        assertNull("too few edges to judge", CleanupDetector.blurry(stats(0.4f, edgeN = 50)))
        assertNull("no edge ratio", CleanupDetector.blurry(stats(null)))

        val defocus = CleanupDetector.blurry(stats(0.6f))!!
        assertEquals(0.6f + 0.35f * 0.8f, defocus.first, 1e-5f)
        assertTrue(defocus.second.single().startsWith("Out of focus"))

        val horizontal = CleanupDetector.blurry(stats(1.5f, x = 0.5f, y = 1.4f))!!
        assertEquals(0.55f + 0.35f * 0.5f, horizontal.first, 1e-5f)
        assertTrue(horizontal.second.single().contains("horizontally"))
        assertTrue(CleanupDetector.blurry(stats(1.5f, x = 1.2f, y = 0.4f))!!.second.single().contains("vertically"))
        assertNull("one direction only, and steady", CleanupDetector.blurry(stats(1.5f, x = 1.2f, y = null)))
    }

    @Test fun lowDetailRules() {
        assertEquals(emptyList<String>(), CleanupDetector.lowDetail(stats(2.0f)))
        assertEquals(listOf("Almost no edges anywhere."), CleanupDetector.lowDetail(stats(null, edgeN = 10)))
        assertEquals(listOf("Nearly black."), CleanupDetector.lowDetail(stats(2.0f, luma = 10f, p999 = 40f)))
        val blurred = CleanupDetector.lowDetail(stats(0.5f, luma = 10f, p999 = 40f))
        assertEquals(2, blurred.size)
        assertTrue(blurred[0].startsWith("Out of focus"))
        assertEquals("Nearly black.", blurred[1])
    }

    private fun gray(w: Int, h: Int, v: (Int, Int) -> Int) = IntArray(w * h) { i ->
        val g = v(i % w, i / w).coerceIn(0, 255)
        (0xff shl 24) or (g shl 16) or (g shl 8) or g
    }

    @Test fun pixelStatsSeeASharpStepAndASoftRamp() {
        val w = 64; val h = 64
        val step = PixelStats.measure(gray(w, h) { x, _ -> if (x < 32) 0 else 255 }, w, h)!!
        assertEquals(2.0f, step.edgeRatio!!, 0.05f)
        assertNull("no vertical gradient", step.edgeRatioY)
        assertNull(CleanupDetector.blurry(step))

        val ramp = PixelStats.measure(gray(w, h) { x, _ -> (x - 28) * 32 }, w, h)!!
        assertTrue("soft edge ${ramp.edgeRatio}", ramp.edgeRatio!! < 0.5f)
        assertNotNull(CleanupDetector.blurry(ramp))

        val black = PixelStats.measure(gray(w, h) { _, _ -> 0 }, w, h)!!
        assertEquals(1f, black.fracDark, 0f)
        assertEquals(0f, black.lapVar, 0f)
        assertEquals(listOf("Almost no edges anywhere.", "Nearly black."), CleanupDetector.lowDetail(black))
        assertNull("too small", PixelStats.measure(IntArray(16), 4, 4))
    }

    private fun unit(vararg v: Float): FloatArray { val n = sqrt(v.sumOf { (it * it).toDouble() }).toFloat(); return FloatArray(v.size) { v[it] / n } }

    @Test fun duplicatesKeepTheBestPhoto() = runBlocking {
        // 1 & 2: same bytes; 3 & 4: near-identical burst, 4 is sharper; 5: unrelated
        val vectors = listOf(unit(1f, 0f, 0f), unit(1f, 0f, 0f), unit(0f, 1f, 0.05f), unit(0f, 1f, 0.06f), unit(0f, 0f, 1f))
        val ids = longArrayOf(1, 2, 3, 4, 5)
        val st = mapOf(
            1L to CleanupStats(hash = "aa", edgeRatio = 2f), 2L to CleanupStats(hash = "aa", edgeRatio = 2f),
            3L to CleanupStats(hash = "b3", edgeRatio = 0.6f, lapVar = 5f, lapTileMax = 10f, width = 4000, height = 3000),
            4L to CleanupStats(hash = "b4", edgeRatio = 2.2f, lapVar = 200f, lapTileMax = 400f, width = 4000, height = 3000),
            5L to CleanupStats(hash = "c5", edgeRatio = 2f),
        )
        val t0 = 1_700_000_000_000L
        val detector = CleanupDetector(
            ids, { vectors[it] }, st, listOf(t0, t0 + 1000, t0 + 60_000, t0 + 61_000, t0 + 90_000_000),
            prompts = null, concepts = emptyList(), conceptP = null, scale = 112.8f, bias = -16.8f,
        )
        val groups = detector.detect { emptyMap() }
        assertEquals(listOf(CleanupKind.EXACT_DUPLICATE, CleanupKind.NEAR_DUPLICATE), groups.map { it.kind })
        assertEquals(listOf(1L, 2L), groups[0].photos)
        assertEquals(1L, groups[0].keep)
        assertEquals(listOf(3L, 4L), groups[1].photos)
        assertEquals(4L, groups[1].keep)
        assertTrue(groups[1].burst)
    }
}
