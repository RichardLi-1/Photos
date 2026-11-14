package app.photosearch.index

import android.content.Context
import android.provider.MediaStore
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import app.photosearch.cleanup.StatsWorker
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import java.util.concurrent.TimeUnit

/**
 * - catch-up: one-time, unique, battery-not-low (+ charging if the user asked). Enqueued when the app opens or access
 *   changes; KEEP so it never restarts a running job. Retries with backoff after being stopped (it resumes).
 * - new photos: re-run when MediaStore images change (content-URI trigger), same constraints.
 * - nightly: periodic, charging + battery-not-low + idle, as a safety net.
 * - Clean Up stats: after each indexing run, same constraints (+ storage not low); never while indexing runs.
 * Android 16+ counts all of these against the app's job runtime quota: every worker is resumable, so a stop only delays.
 */
object IndexScheduler {
    private const val CATCH_UP = "index-catch-up"
    private const val NEW_PHOTOS = "index-new-photos"
    private const val PERIODIC = "index-periodic"

    fun schedule(context: Context, onlyWhileCharging: Boolean, replace: Boolean = false) {
        val wm = WorkManager.getInstance(context)
        val base = Constraints.Builder().setRequiresBatteryNotLow(true).setRequiresCharging(onlyWhileCharging).build()
        wm.enqueueUniqueWork(
            CATCH_UP, if (replace) ExistingWorkPolicy.REPLACE else ExistingWorkPolicy.KEEP,
            OneTimeWorkRequestBuilder<IndexWorker>().setConstraints(base)
                .setBackoffCriteria(BackoffPolicy.LINEAR, 1, TimeUnit.MINUTES).build(),
        )
        armNewPhotos(context, onlyWhileCharging, ExistingWorkPolicy.KEEP)
        val nightly = Constraints.Builder().setRequiresCharging(true).setRequiresBatteryNotLow(true).setRequiresDeviceIdle(true).build()
        wm.enqueueUniquePeriodicWork(
            PERIODIC, ExistingPeriodicWorkPolicy.KEEP,
            PeriodicWorkRequestBuilder<IndexWorker>(1, TimeUnit.DAYS).setConstraints(nightly).build(),
        )
    }

    /** Content-URI triggers fire once; the triggered worker re-arms itself by chaining a fresh one after it. */
    fun armNewPhotos(context: Context, onlyWhileCharging: Boolean, policy: ExistingWorkPolicy) {
        val trigger = Constraints.Builder().setRequiresBatteryNotLow(true).setRequiresCharging(onlyWhileCharging)
            .addContentUriTrigger(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, true)
            .setTriggerContentUpdateDelay(30, TimeUnit.SECONDS).build()
        WorkManager.getInstance(context).enqueueUniqueWork(
            NEW_PHOTOS, policy, OneTimeWorkRequestBuilder<IndexWorker>().setConstraints(trigger).addTag(NEW_PHOTOS_TAG).build(),
        )
    }

    const val NEW_PHOTOS_TAG = "new-photos"
    private const val STATS = "cleanup-stats"

    /**
     * Clean Up's stats pass. After indexing it is appended (a pass that is just ending still gets a successor);
     * when Clean Up opens it is only started if none is pending.
     */
    fun scheduleStats(context: Context, onlyWhileCharging: Boolean, afterIndexing: Boolean = false) {
        val c = Constraints.Builder().setRequiresBatteryNotLow(true).setRequiresCharging(onlyWhileCharging)
            .setRequiresStorageNotLow(true).build()
        WorkManager.getInstance(context).enqueueUniqueWork(
            STATS, if (afterIndexing) ExistingWorkPolicy.APPEND_OR_REPLACE else ExistingWorkPolicy.KEEP,
            OneTimeWorkRequestBuilder<StatsWorker>().setConstraints(c)
                .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, 5, TimeUnit.MINUTES).build(),
        )
    }

    /** The user's Pause: stops indexing and the stats pass (both resume on the next "Index now" or app start). */
    fun pause(context: Context) {
        val wm = WorkManager.getInstance(context)
        wm.cancelUniqueWork(CATCH_UP)
        wm.cancelUniqueWork(STATS)
    }

    /** The stats pass: the running or waiting request, if any. */
    fun stats(context: Context): Flow<WorkInfo?> =
        WorkManager.getInstance(context).getWorkInfosForUniqueWorkFlow(STATS).map { infos ->
            infos.firstOrNull { it.state == WorkInfo.State.RUNNING } ?: infos.firstOrNull { !it.state.isFinished }
        }

    /** True while the catch-up indexer runs. */
    fun indexing(context: Context): Flow<Boolean> =
        WorkManager.getInstance(context).getWorkInfosForUniqueWorkFlow(CATCH_UP).map { infos -> infos.any { it.state == WorkInfo.State.RUNNING } }

    /** Running progress of the catch-up job (done, todo), or null when idle. */
    fun progress(context: Context): Flow<Pair<Int, Int>?> =
        WorkManager.getInstance(context).getWorkInfosForUniqueWorkFlow(CATCH_UP).map { infos ->
            infos.firstOrNull { it.state == WorkInfo.State.RUNNING }?.progress?.let {
                it.getInt(IndexWorker.KEY_DONE, 0) to it.getInt(IndexWorker.KEY_TODO, 0)
            }
        }
}
