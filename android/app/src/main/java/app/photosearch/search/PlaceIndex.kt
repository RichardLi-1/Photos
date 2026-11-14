package app.photosearch.search

import app.photosearch.data.VectorFile
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.yield

/**
 * "Same place": cosine in the [PlaceHead]'s space plus shooting-session propagation (search.py `_same_place`,
 * ios/Core/Search/PlaceHead.swift `PlaceIndex`). The projected 512-d vectors are kept like the SigLIP ones: in memory
 * as fp16 and in an append-only file. The indexer projects each new photo (~2 ms on top of the image tower) and
 * back-fills photos indexed before the head existed, so a tap on Same Place doesn't have to project the library.
 */
class PlaceIndex(val head: PlaceHead, private val file: VectorFile) {
    val index = VectorIndex(head.dim)
    @Volatile private var loaded = false
    private val backfillLock = Mutex()

    /** Load once; drop vectors of photos that are no longer in the main index. Call off the main thread. */
    @Synchronized fun ensureLoaded(main: VectorIndex) {
        if (loaded) return
        file.load(index)
        index.remove { main.contains(it) }
        loaded = true
    }

    /** Projects freshly embedded SigLIP vectors and stores them (a photo re-added later keeps its latest vector). */
    fun add(batch: List<Pair<Long, FloatArray>>) {
        if (batch.isEmpty()) return
        val x = FloatArray(batch.size * head.inDim)
        batch.forEachIndexed { r, (_, v) -> v.copyInto(x, r * head.inDim) }
        val z = head.embed(x, batch.size)
        val out = batch.mapIndexed { r, (id, _) -> id to z.copyOfRange(r * head.dim, (r + 1) * head.dim) }
        file.append(out)
        out.forEach { (id, v) -> index.put(id, v) }
    }

    /** After deletions: keep only [keep]; rewrite the file when it is mostly dead rows. */
    fun drop(keep: (Long) -> Boolean) {
        index.remove(keep)
        if (file.recordCount() > index.size * 5L / 4 + 64) file.compact(index)
    }

    fun missing(main: VectorIndex): List<Long> = main.ids().filter { !index.contains(it) }

    /** Projects every photo of [main] that has no place vector yet. One caller at a time; cancellable between chunks. */
    suspend fun backfill(main: VectorIndex, stop: () -> Boolean = { false }, progress: (Int, Int) -> Unit = { _, _ -> }) =
        backfillLock.withLock {
            val todo = missing(main)
            var done = 0
            for (chunk in todo.chunked(64)) {
                if (stop()) break
                yield()
                add(chunk.mapNotNull { id -> main.vector(id)?.let { id to it } })
                done += chunk.size
                progress(done, todo.size)
            }
        }

    /** Other photos of the same room/place as [ref], best first, or null if [ref] has no place vector. */
    fun samePlace(ref: Long, takenMs: Map<Long, Long?>, limit: Int = 120): List<SearchHit>? {
        val q = index.vector(ref) ?: return null
        val raw = index.scores(q)
        val ids = LongArray(raw.size) { index.idAt(it) }
        val sim = Sessions.propagate(raw, Sessions.assign(List(ids.size) { takenMs[ids[it]] }))
        for (r in ids.indices) if (ids[r] == ref) sim[r] = Float.NEGATIVE_INFINITY
        return Ranking.topK(sim, limit).map { SearchHit(ids[it], sim[it], 0f) }
    }
}
