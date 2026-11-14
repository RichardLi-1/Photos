package app.photosearch.ui

import android.Manifest
import android.app.Application
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import androidx.core.content.ContextCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import app.photosearch.AppGraph
import app.photosearch.agent.Router
import app.photosearch.data.IndexCounts
import app.photosearch.data.MediaPhoto
import app.photosearch.index.IndexScheduler
import app.photosearch.ml.ImagePreprocess
import app.photosearch.ml.MissingModelException
import app.photosearch.search.Explainer
import app.photosearch.search.SearchRequest
import app.photosearch.tools.PhotoTools
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.format.FormatStyle

enum class Access { NONE, PARTIAL, FULL }

sealed interface Query {
    data class Text(val q: String) : Query
    data class Similar(val id: Long) : Query
    data class SamePlace(val id: Long) : Query
    data class Image(val uri: Uri, val text: String = "") : Query
    data class Album(val id: Long, val name: String) : Query
}

data class Explanation(
    val id: Long, val label: String, val shared: List<String>, val textHits: List<String>, val date: String?,
    val keywords: List<String> = emptyList(), val indexed: Boolean = true,
)

data class AlbumInfo(val id: Long, val name: String, val count: Int)

data class UiState(
    val access: Access = Access.NONE,
    val browse: List<MediaPhoto> = emptyList(),
    val query: Query? = null,
    val results: List<Long>? = null,
    val status: String? = null,
    val searching: Boolean = false,
    val counts: IndexCounts = IndexCounts(0, 0, 0, 0),
    val progress: Pair<Int, Int>? = null,
    val modelsMissing: Boolean = false,
    val explanation: Explanation? = null,
    val selection: Set<Long> = emptySet(),
    val card: AssistantCard? = null,         // shown only while the grid shows card.query
    val notice: String? = null,              // a short confirmation in the status pill
    val cleanUp: CleanupFilter? = null,      // non-null: the Clean Up screen is open (on this filter)
    val placeAvailable: Boolean = false,
) {
    /** The ids the grid shows, in order. */
    val shown: List<Long> get() = results ?: browse.map { it.id }
}

sealed interface TrashResult {
    data class Moved(val n: Int) : TrashResult
    data object Declined : TrashResult
    data class Failed(val message: String) : TrashResult
}

class MainViewModel(app: Application) : AndroidViewModel(app) {
    val g = AppGraph.get(app)
    val thumbs = Thumbnails(app.contentResolver, g.scanner)
    private val _state = MutableStateFlow(UiState(modelsMissing = !g.encoder.modelsAvailable))
    val state: StateFlow<UiState> = _state
    val assistant = Assistant(this)
    private var searchJob: Job? = null
    @Volatile private var queryVector: FloatArray? = null
    private var taken: Map<Long, Long?> = emptyMap()

    init {
        viewModelScope.launch {
            IndexScheduler.progress(app).collect { p ->
                _state.update { it.copy(progress = p) }
                refreshCounts()
            }
        }
        viewModelScope.launch(Dispatchers.IO) {
            val ok = g.places != null
            _state.update { it.copy(placeAvailable = ok) }
        }
    }

    internal fun update(f: (UiState) -> UiState) = _state.update(f)

    /** Re-check access (it can change in system settings while we're paused) and reload. */
    fun onResume() {
        val a = access(getApplication())
        val changed = a != _state.value.access
        _state.update { it.copy(access = a) }
        if (a != Access.NONE && (changed || _state.value.browse.isEmpty())) {
            reloadLibrary()
            IndexScheduler.schedule(getApplication(), g.settings.onlyWhileCharging.value)
        }
    }

    fun reloadLibrary() = viewModelScope.launch(Dispatchers.IO) {
        val all = g.scanner.all()
        taken = all.associate { it.id to it.takenMs }
        g.ensureLoaded()
        _state.update { it.copy(browse = all) }
        refreshCounts()
    }

    private suspend fun refreshCounts() = withContext(Dispatchers.IO) {
        val c = g.db.counts()
        _state.update { it.copy(counts = c) }
    }

    // ---------------------------------------------------------------- the search field

    /** The search field's Search key: a search, a question (Ask) or a command, by [Router]'s rules. */
    fun submit(text: String) {
        val q = text.trim()
        if (q.isEmpty()) return search(null)
        assistant.reset()
        when (Router.route(q)) {
            Router.Route.SEARCH -> search(Query.Text(q))
            Router.Route.QUESTION -> assistant.ask(q)
            Router.Route.COMMAND -> assistant.run(q)
        }
    }

    fun search(q: Query?) {
        searchJob?.cancel()
        queryVector = null
        _state.update {
            it.copy(query = q, results = null, status = null, explanation = null, searching = q != null, selection = emptySet(),
                card = if (q == null) null else it.card)
        }
        if (q == null) { assistant.reset(); return }
        searchJob = viewModelScope.launch(Dispatchers.Default) {
            val t0 = SystemClock.elapsedRealtime()
            var status: (Int, Long) -> String = { n, ms -> "$n best matches · $ms ms · on-device" }
            val ids = try {
                g.ensureLoaded()
                when (q) {
                    is Query.Text -> {
                        val res = g.searcher.search(SearchRequest(text = q.q))
                        queryVector = res.queryVector
                        val dates = res.query?.phrase?.let { " · “$it”" } ?: ""
                        status = { n, ms -> "$n best matches$dates · $ms ms · on-device" }
                        res.hits.map { it.id }
                    }
                    is Query.Similar -> g.searcher.search(SearchRequest(similarTo = q.id)).hits.map { it.id }
                    is Query.Image -> {
                        val bmp = ImagePreprocess.decodeSampled(getApplication<Application>().contentResolver, q.uri)
                        val v = g.encoder.embedImage(bmp)
                        val res = g.searcher.search(SearchRequest(text = q.text.ifBlank { null }, imageVector = v))
                        queryVector = res.queryVector
                        res.hits.map { it.id }
                    }
                    is Query.SamePlace -> {
                        status = { n, ms -> "$n photos of the same place · $ms ms · on-device" }
                        samePlace(q.id)
                    }
                    is Query.Album -> {
                        status = { n, _ -> if (n == 1) "“${q.name}” · 1 photo" else "“${q.name}” · $n photos" }
                        g.db.albumPhotos(q.id)
                    }
                }
            } catch (e: MissingModelException) {
                _state.update { it.copy(searching = false, modelsMissing = true, status = "Search model not installed") }
                return@launch
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.update { it.copy(searching = false, status = "Search failed: ${e.message}") }
                return@launch
            }
            val ms = SystemClock.elapsedRealtime() - t0
            val c = _state.value.counts
            val partial = if (c.embedded < c.total) " · ${c.embedded} of ${c.total} indexed" else ""
            _state.update { it.copy(results = ids, searching = false, status = status(ids.size, ms) + partial) }
        }
    }

    /** "Same place" photos; projects photos indexed before the place head existed on first use (persisted). */
    private suspend fun samePlace(id: Long): List<Long> {
        val p = g.places ?: error("Same Place isn’t in this build")
        p.ensureLoaded(g.index)
        if (!p.index.contains(id) || p.missing(g.index).isNotEmpty()) {
            p.backfill(g.index, progress = { d, n -> _state.update { it.copy(status = "Preparing Same Place… $d of $n photos") } })
        }
        return p.samePlace(id, g.db.takenTimes())?.map { it.id } ?: error("This photo isn’t indexed yet")
    }

    /** The same search as the search field (date words included), with a command's limit. */
    internal suspend fun commandSearch(query: String, limit: Int): List<Long> = withContext(Dispatchers.Default) {
        g.ensureLoaded()
        val res = g.searcher.search(SearchRequest(text = query, k = limit))
        queryVector = res.queryVector
        res.hits.map { it.id }
    }

    /** The grid shows exactly the photos a command will use. */
    internal fun showResults(q: Query, ids: List<Long>) {
        searchJob?.cancel()
        _state.update {
            it.copy(query = q, results = ids, searching = false, explanation = null, selection = emptySet(),
                status = if (ids.size == 1) "1 photo" else "${ids.size} photos")
        }
    }

    // ---------------------------------------------------------------- match card

    fun explain(id: Long) = viewModelScope.launch(Dispatchers.Default) {
        val e = try {
            explanation(id)
        } catch (e: Exception) {
            Explanation(id, "In this photo", emptyList(), emptyList(), date(id))
        }
        _state.update { it.copy(explanation = e) }
        // keywords take a little longer (7.7k concepts): show the card first, then add them
        val kw = runCatching { g.index.vector(id)?.let { v -> g.tagger?.keywords(v) } }.getOrNull().orEmpty()
        if (kw.isNotEmpty()) _state.update { s -> s.explanation?.takeIf { it.id == id }?.let { s.copy(explanation = it.copy(keywords = kw)) } ?: s }
    }

    fun dismissExplanation() = _state.update { it.copy(explanation = null) }

    private fun explanation(id: Long): Explanation {
        val ex = g.explainer
        val v = g.index.vector(id) ?: return Explanation(id, "Not indexed yet", emptyList(), emptyList(), date(id), indexed = false)
        val q = _state.value.query
        val qv = queryVector
        var (label, shared) = when {
            q is Query.Text && qv != null -> "Matches “${q.q}”" to ex.matchedText(qv, v)
            q is Query.Similar -> "In common with that photo" to (g.index.vector(q.id)?.let { ex.sharedWithImage(it, v) } ?: emptyList())
            q is Query.SamePlace -> "In common with that photo" to (g.index.vector(q.id)?.let { ex.sharedWithImage(it, v) } ?: emptyList())
            q is Query.Image && qv != null -> "In common with your photo" to ex.sharedWithImage(qv, v)
            else -> "In this photo" to ex.tags(v)
        }
        if (shared.isEmpty() && q != null) { label = "Overall look"; shared = ex.tags(v, k = 3) }
        val textHits = if (q is Query.Text) Explainer.wordHits(q.q, g.db.get(id)?.ocr) else emptyList()
        return Explanation(id, label, shared, textHits, date(id))
    }

    fun date(id: Long): String? = (taken[id] ?: g.db.get(id)?.takenMs)?.let {
        DateTimeFormatter.ofLocalizedDate(FormatStyle.MEDIUM).format(Instant.ofEpochMilli(it).atZone(ZoneId.systemDefault()))
    }

    // ---------------------------------------------------------------- selection and photo actions

    fun toggleSelect(id: Long) = _state.update { s -> s.copy(selection = if (id in s.selection) s.selection - id else s.selection + id) }

    fun clearSelection() = _state.update { it.copy(selection = emptySet()) }

    /** The selected photos, in grid order. */
    fun selectedInOrder(): List<Long> = _state.value.let { s -> s.shown.filter { it in s.selection } }

    /** A name to suggest for "Save as album": what the grid shows. */
    fun suggestedAlbumName(): String = when (val q = _state.value.query) {
        is Query.Text -> q.q.replaceFirstChar { it.uppercase() }
        is Query.Similar -> "More like this"
        is Query.SamePlace -> "Same place"
        is Query.Album -> q.name
        else -> ""
    }

    suspend fun albums(): List<AlbumInfo> = withContext(Dispatchers.IO) { g.db.albums().map { (id, name, n) -> AlbumInfo(id, name, n) } }

    fun addSelectionToAlbum(album: AlbumInfo) = viewModelScope.launch(Dispatchers.IO) {
        val ids = selectedInOrder()
        if (ids.isEmpty()) return@launch
        val added = g.db.addToAlbumCounting(album.id, ids)
        clearSelection()
        showNotice(albumMessage(added, album.name))
    }

    fun saveSelectionAsAlbum(name: String) = viewModelScope.launch(Dispatchers.IO) {
        val ids = selectedInOrder()
        val n = name.trim().take(120)
        if (ids.isEmpty() || n.isEmpty()) return@launch
        val id = g.db.findAlbum(n) ?: g.db.createAlbum(n)
        val added = g.db.addToAlbumCounting(id, ids)
        clearSelection()
        showNotice(albumMessage(added, g.db.albumName(id) ?: n))
    }

    fun deleteSelection() = viewModelScope.launch {
        val ids = selectedInOrder()
        if (ids.isEmpty()) return@launch
        if (ids.size > PhotoTools.MAX_TRASH) return@launch showNotice("That’s ${ids.size} photos; at most ${PhotoTools.MAX_TRASH} at a time.")
        when (val r = trash(ids, "Selected in Photo Search")) {
            is TrashResult.Moved -> showNotice(if (r.n == 1) "Moved 1 photo to the trash" else "Moved ${r.n} photos to the trash")
            TrashResult.Declined -> Unit
            is TrashResult.Failed -> showNotice(r.message)
        }
    }

    /**
     * Moves photos to the system trash: PhotoTools' dry run + confirm token, then Android's own confirmation dialog.
     * Restorable for about 30 days. Drops them from the grid and from Clean Up right away.
     */
    internal suspend fun trash(ids: List<Long>, reason: String): TrashResult = withContext(Dispatchers.IO) {
        try {
            val preview = g.tools.trashPhotos(ids, reason, dryRun = true, token = null)
            val token = preview.optString("confirm_token", "")
            if (token.isEmpty()) return@withContext TrashResult.Failed("Those photos aren’t on this phone any more.")
            val todo = preview.getJSONArray("photo_ids").let { a -> List(a.length()) { a.getLong(it) } }
            val r = g.tools.trashPhotos(todo, reason, dryRun = false, token = token)
            if (r.optBoolean("declined_by_user", false)) return@withContext TrashResult.Declined
            dropFromGrid(todo.toSet())
            g.cleanup.forget(todo)
            TrashResult.Moved(todo.size)
        } catch (e: PhotoTools.ToolError) {
            TrashResult.Failed(e.message ?: "Couldn’t delete")
        }
    }

    /** Takes deleted photos out of what's shown; the indexer's next sync drops them from the index. */
    internal fun dropFromGrid(ids: Set<Long>) = _state.update { s ->
        s.copy(
            results = s.results?.filter { it !in ids },
            browse = s.browse.filter { it.id !in ids },
            selection = s.selection - ids,
            explanation = s.explanation?.takeIf { it.id !in ids },
        )
    }

    private fun albumMessage(added: Int, name: String) = when (added) {
        0 -> "Already in “$name”"
        1 -> "Added 1 photo to “$name”"
        else -> "Added $added photos to “$name”"
    }

    fun showNotice(message: String) = _state.update { it.copy(notice = message) }
    fun clearNotice(message: String) = _state.update { if (it.notice == message) it.copy(notice = null) else it }

    // ---------------------------------------------------------------- Clean Up

    fun openCleanUp(filter: CleanupFilter = CleanupFilter.ALL) {
        _state.update { it.copy(cleanUp = filter, explanation = null, selection = emptySet()) }
        IndexScheduler.scheduleStats(getApplication(), g.settings.onlyWhileCharging.value) // picks up anything not measured yet
    }

    fun closeCleanUp() = _state.update { it.copy(cleanUp = null) }

    // ---------------------------------------------------------------- settings

    fun setOcr(on: Boolean) {
        g.settings.setOcr(on)
        if (on) IndexScheduler.schedule(getApplication(), g.settings.onlyWhileCharging.value, replace = true)
    }

    fun setOnlyWhileCharging(on: Boolean) {
        g.settings.setOnlyWhileCharging(on)
        IndexScheduler.schedule(getApplication(), on, replace = true)
    }

    fun indexNow() { IndexScheduler.schedule(getApplication(), g.settings.onlyWhileCharging.value, replace = true) }
    fun pauseIndexing() { IndexScheduler.pause(getApplication()) }

    companion object {
        fun permissionsToRequest(): Array<String> = when {
            Build.VERSION.SDK_INT >= 34 -> arrayOf(Manifest.permission.READ_MEDIA_IMAGES, Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED)
            Build.VERSION.SDK_INT >= 33 -> arrayOf(Manifest.permission.READ_MEDIA_IMAGES)
            else -> arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
        }

        fun access(ctx: Context): Access {
            fun ok(p: String) = ContextCompat.checkSelfPermission(ctx, p) == PackageManager.PERMISSION_GRANTED
            return when {
                Build.VERSION.SDK_INT >= 33 && ok(Manifest.permission.READ_MEDIA_IMAGES) -> Access.FULL
                Build.VERSION.SDK_INT >= 34 && ok(Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED) -> Access.PARTIAL
                Build.VERSION.SDK_INT < 33 && ok(Manifest.permission.READ_EXTERNAL_STORAGE) -> Access.FULL
                else -> Access.NONE
            }
        }
    }
}
