package app.photosearch.cleanup

import android.content.ContentResolver
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.PowerManager
import androidx.work.CoroutineWorker
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import app.photosearch.AppGraph
import app.photosearch.data.PhotoDb
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.security.MessageDigest

/**
 * Clean Up's stats pass: for every indexed photo, pixel stats from a 384 px decode, the SHA-1 of its original bytes,
 * and its near-duplicate candidates (cosine ≥ 0.95 against every photo measured before it, so each pair is compared
 * once over the library's life). Runs after indexing with the indexer's constraints, a batch at a time, so it resumes
 * wherever the system stopped it (Android 16 counts these jobs against the app's runtime quota).
 */
class StatsWorker(context: Context, params: WorkerParameters) : CoroutineWorker(context, params) {
    private val g = AppGraph.get(context)

    override suspend fun doWork(): Result = withContext(Dispatchers.Default) {
        g.ensureLoaded()
        val done = HashSet(g.db.statsDone())
        var (measured, total) = g.db.statsCounts()
        while (!isStopped) {
            if (DeviceConditions.pauseReason(applicationContext) != null) return@withContext Result.retry()
            // Never alongside the indexer: it holds indexLock for its whole run and starts this pass again when it ends.
            if (!g.indexLock.tryLock()) return@withContext Result.success()
            val n = try { batch(done) } finally { g.indexLock.unlock() }
            if (n == 0) break
            measured += n
            setProgress(workDataOf(KEY_DONE to measured, KEY_TODO to total))
        }
        Result.success()
    }

    /** Measures up to [BATCH] photos and saves them in one transaction; 0 when nothing is left (or stopped). */
    private fun batch(done: MutableSet<Long>): Int {
        val ids = g.db.pendingStats(BATCH)
        if (ids.isEmpty()) return 0
        val info = g.db.getAll(ids).associateBy { it.id }
        val rows = ArrayList<PhotoDb.StatsRow>(ids.size)
        val pairs = ArrayList<Triple<Long, Long, Float>>()
        for (id in ids) {
            if (isStopped) return 0 // the batch is dropped; the next run measures it again
            val (stats, error) = StatsPass.measure(g.app.contentResolver, g.scanner.uri(id), info[id]?.width ?: 0, info[id]?.height ?: 0)
            rows += PhotoDb.StatsRow(id, stats, error)
            g.index.vector(id)?.let { v ->
                val sim = g.index.scores(v)
                for (r in sim.indices) {
                    if (sim[r] < CleanupDetector.CANDIDATE_COS) continue
                    val other = g.index.idAt(r)
                    if (other != id && other in done) pairs += Triple(id, other, sim[r])
                }
            }
            done += id
        }
        g.db.saveStats(rows, pairs)
        return rows.size
    }

    companion object {
        const val KEY_DONE = "done"
        const val KEY_TODO = "todo"
        private const val BATCH = 8
    }
}

/** Measuring one photo, CPU only. */
object StatsPass {
    fun measure(resolver: ContentResolver, uri: Uri, width: Int, height: Int): Pair<CleanupStats?, String?> {
        val hashed = runCatching { sha1(resolver, uri) }.getOrNull()
        var ow = width
        var oh = height
        val bmp = try {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(resolver, uri)) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.isMutableRequired = false
                decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
                val w = info.size.width
                val h = info.size.height
                if (ow <= 0 || oh <= 0) { ow = w; oh = h }
                val scale = minOf(1.0, CleanupStats.SIDE.toDouble() / maxOf(w, h, 1))
                decoder.setTargetSize(maxOf(8, Math.round(w * scale).toInt()), maxOf(8, Math.round(h * scale).toInt()))
            } // ImageDecoder applies EXIF orientation itself
        } catch (e: Exception) {
            return null to "unreadable"
        }
        try {
            val argb = if (bmp.config == Bitmap.Config.ARGB_8888) bmp else bmp.copy(Bitmap.Config.ARGB_8888, false)
            val w = argb.width
            val h = argb.height
            val px = IntArray(w * h)
            argb.getPixels(px, 0, w, 0, 0, w, h) // non-premultiplied sRGB
            val k = minOf(1.0, 96.0 / maxOf(w, h, 1))
            val sw = maxOf(8, Math.round(w * k).toInt())
            val sh = maxOf(8, Math.round(h * k).toInt())
            val small = Bitmap.createScaledBitmap(argb, sw, sh, true)
            val spx = IntArray(sw * sh)
            small.getPixels(spx, 0, sw, 0, 0, sw, sh)
            if (small !== argb) small.recycle()
            if (argb !== bmp) argb.recycle()
            val s = PixelStats.measure(px, w, h, spx, sw, sh) ?: return null to "too small"
            return s.copy(hash = hashed?.first, bytes = hashed?.second, width = ow, height = oh) to null
        } catch (e: Exception) {
            return null to (e.message ?: "unreadable")
        } finally {
            bmp.recycle()
        }
    }

    /**
     * SHA-1 of the bytes MediaStore serves (cleanup.py's exact-duplicate key). Without ACCESS_MEDIA_LOCATION Android
     * zeroes the GPS tags in that stream; identical files still hash identically.
     */
    private fun sha1(resolver: ContentResolver, uri: Uri): Pair<String, Long>? {
        val md = MessageDigest.getInstance("SHA-1")
        var n = 0L
        resolver.openInputStream(uri)?.use { s ->
            val buf = ByteArray(256 * 1024)
            while (true) {
                val r = s.read(buf)
                if (r < 0) break
                md.update(buf, 0, r)
                n += r
            }
        } ?: return null
        return md.digest().joinToString("") { "%02x".format(it) } to n
    }
}

/** The background passes' pause rules beyond WorkManager's constraints (battery not low, charging if asked). */
object DeviceConditions {
    fun pauseReason(context: Context): String? {
        val pm = context.getSystemService(PowerManager::class.java) ?: return null
        return when {
            pm.currentThermalStatus >= PowerManager.THERMAL_STATUS_SEVERE -> "Cooling down"
            pm.isPowerSaveMode -> "Battery Saver is on"
            else -> null
        }
    }
}
