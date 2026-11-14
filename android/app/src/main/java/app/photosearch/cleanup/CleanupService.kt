package app.photosearch.cleanup

import app.photosearch.AppGraph
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.util.concurrent.ConcurrentHashMap

/**
 * Clean Up groups from what the stats pass stored plus the in-memory vectors. One pass over the library (a few seconds
 * on a big one); cached until photos, stats or candidate pairs change.
 */
class CleanupService(private val g: AppGraph) {
    private val lock = Mutex()
    private var prompts: CleanupPrompts? = null
    private var cached: Pair<String, List<CleanupGroup>>? = null
    private val removed = ConcurrentHashMap.newKeySet<Long>() // deleted here, still in the index until the next scan

    /** Photos deleted from Clean Up: hidden until the indexer's next sync drops them. */
    fun forget(ids: Collection<Long>) { removed += ids }

    suspend fun groups(): List<CleanupGroup> = lock.withLock {
        withContext(Dispatchers.Default) {
            g.ensureLoaded()
            val ids = g.index.ids().filter { it !in removed }.sorted().toLongArray()
            val (measured, _) = g.db.statsCounts()
            val pairs = g.db.nearPairs()
            val key = "${ids.size}/${ids.lastOrNull()}/$measured/${pairs.size}/${removed.size}"
            cached?.let { (k, groups) -> if (k == key) return@withContext groups }

            val row = HashMap<Long, Int>(ids.size * 2).apply { ids.forEachIndexed { r, id -> put(id, r) } }
            val taken = g.db.takenTimes()
            val explainer = runCatching { g.explainer }.getOrNull()
            val (scale, bias) = g.calibration
            val detector = CleanupDetector(
                ids = ids,
                vector = { r -> g.index.vector(ids[r]) ?: FloatArray(AppGraph.DIM) },
                stats = g.db.loadStats(),
                taken = ids.map { taken[it] },
                prompts = promptBank(),
                concepts = explainer?.concepts ?: emptyList(),
                conceptP = explainer?.let { e -> { v: FloatArray -> e.p(v) } },
                scale = scale,
                bias = bias,
                pairs = pairs.mapNotNull { (a, b, s) ->
                    val ra = row[a] ?: return@mapNotNull null
                    val rb = row[b] ?: return@mapNotNull null
                    Triple(ra, rb, s)
                },
            )
            val groups = detector.detect { list -> g.db.ocrLengths(list) }
            cached = key to groups
            groups
        }
    }

    /** The zero-shot prompts, embedded once per process (needs the text model; without it only pixel rules run). */
    private fun promptBank(): CleanupPrompts? {
        prompts?.let { return it }
        if (!g.encoder.modelsAvailable) return null
        return runCatching { CleanupPrompts.build { g.encoder.embedText(it) } }.getOrNull()?.also { prompts = it }
    }
}
