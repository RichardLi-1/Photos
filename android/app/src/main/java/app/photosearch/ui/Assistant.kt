package app.photosearch.ui

import androidx.lifecycle.viewModelScope
import app.photosearch.agent.AgentPlan
import app.photosearch.agent.PlannerContext
import app.photosearch.agent.Router
import app.photosearch.tools.PhotoTools
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** The card above the search field. It belongs to one grid: it shows only while the grid shows [query]. */
data class AssistantCard(val id: Long, val query: Query?, val content: CardContent)

sealed interface CardContent {
    data class Ask(val question: String, val searched: String) : CardContent  // no model to answer: the matching photos as evidence
    data class Working(val text: String) : CardContent
    data class Message(val text: String, val albums: List<AlbumInfo> = emptyList()) : CardContent
    data class CleanUp(val kind: AgentPlan.CleanupKind?) : CardContent
    data class Preview(val preview: CommandPreview) : CardContent            // waits for Confirm
    data class Running(val preview: CommandPreview) : CardContent
    data class Done(val text: String) : CardContent
    data class Failed(val text: String) : CardContent
}

/** What a confirmed command will change. */
data class CommandPreview(val change: Change, val photos: List<Long>, val command: String) {
    sealed interface Change {
        data class NewAlbum(val name: String) : Change
        data class AddToAlbum(val album: AlbumInfo) : Change
        data object Delete : Change
    }

    val isDelete get() = change is Change.Delete

    val title: String
        get() {
            val n = photos.size
            return when (change) {
                is Change.NewAlbum -> if (n == 1) "Add 1 photo to new album “${change.name}”" else "Add $n photos to new album “${change.name}”"
                is Change.AddToAlbum -> if (n == 1) "Add 1 photo to “${change.album.name}”" else "Add $n photos to “${change.album.name}”"
                Change.Delete -> if (n == 1) "Delete 1 photo" else "Delete $n photos"
            }
        }

    val detail: String
        get() = when (change) {
            is Change.NewAlbum, is Change.AddToAlbum -> "Albums are kept in Photo Search on this phone. Your photos aren’t moved or changed."
            Change.Delete -> "They move to the trash, where you can restore them for 30 days. Android asks you to confirm once more."
        }
}

/**
 * Ask and commands from the search field (docs/mac-app.md "Ask and commands", "Changing photos"); a port of
 * desktop/macos/Sources/UI/Assistant.swift. A command is planned ([AppGraph.planner]), its photos are found, and anything
 * that changes the library becomes a preview card that runs only on Confirm, like the web Executor's dry run plus
 * confirm token.
 */
class Assistant(private val vm: MainViewModel) {
    private val g get() = vm.g
    private var job: Job? = null
    private var nextId = 0L

    private fun card(query: Query?, content: CardContent) = vm.update { it.copy(card = AssistantCard(++nextId, query, content)) }

    fun reset() {
        job?.cancel()
        job = null
        vm.update { it.copy(card = null) }
    }

    // ---------------------------------------------------------------- Ask

    /** No on-device model to answer with yet: search for what the question is about and say so on the card. */
    fun ask(question: String) {
        val searched = Router.searchText(question)
        val q = Query.Text(searched)
        vm.search(q)
        card(q, CardContent.Ask(question, searched))
    }

    // ---------------------------------------------------------------- commands

    fun run(text: String) {
        val start = vm.state.value.query
        val selected = vm.state.value.selection.size
        card(start, CardContent.Working("Working on “$text”…"))
        job = vm.viewModelScope.launch {
            val albums = vm.albums()
            val plan = g.planner.plan(text, PlannerContext(selectionCount = selected, albumNames = albums.map { it.name }))
            execute(plan, start, text, albums)
        }
    }

    fun confirm() {
        val c = vm.state.value.card ?: return
        val preview = (c.content as? CardContent.Preview)?.preview ?: return
        vm.update { it.copy(card = c.copy(content = CardContent.Running(preview))) }
        job = vm.viewModelScope.launch {
            val result = perform(preview)
            vm.update { s -> if (s.card?.id == c.id) s.copy(card = c.copy(content = result)) else s }
        }
    }

    /** Runs a confirmed preview and says what happened. */
    private suspend fun perform(p: CommandPreview): CardContent = when (val change = p.change) {
        is CommandPreview.Change.NewAlbum -> withContext(Dispatchers.IO) {
            val id = g.db.findAlbum(change.name) ?: g.db.createAlbum(change.name)
            val added = g.db.addToAlbumCounting(id, p.photos)
            CardContent.Done(if (added == 1) "Added 1 photo to “${change.name}”." else "Added $added photos to “${change.name}”.")
        }
        is CommandPreview.Change.AddToAlbum -> withContext(Dispatchers.IO) {
            val name = change.album.name
            when (val added = g.db.addToAlbumCounting(change.album.id, p.photos)) {
                0 -> CardContent.Done("They were already in “$name”.")
                1 -> CardContent.Done("Added 1 photo to “$name”.")
                else -> CardContent.Done("Added $added photos to “$name”.")
            }
        }
        CommandPreview.Change.Delete -> when (val r = vm.trash(p.photos, "Command: ${p.command}")) {
            is TrashResult.Moved -> CardContent.Done(if (r.n == 1) "Moved 1 photo to the trash." else "Moved ${r.n} photos to the trash.")
            TrashResult.Declined -> CardContent.Done("Cancelled. Nothing was changed.") // the user said no in Android's own dialog
            is TrashResult.Failed -> CardContent.Failed(r.message)
        }
    }

    // ---------------------------------------------------------------- executor

    private suspend fun execute(plan: AgentPlan, start: Query?, text: String, albums: List<AlbumInfo>) {
        var shown = start
        val say = { content: CardContent -> card(shown, content) }

        plan.reply?.let { return say(CardContent.Message(it)) }
        var photos: List<Long> = emptyList()
        for (step in plan.steps) {
            when (step) {
                is AgentPlan.Step.FindPhotos -> when (val source = step.photos) {
                    AgentPlan.Photos.Selection -> {
                        photos = commandSelection()
                        if (photos.isEmpty()) {
                            return say(CardContent.Message("Which photos? Long-press photos in the grid to select them, or search first, then try again."))
                        }
                    }
                    is AgentPlan.Photos.Search -> {
                        val ids = try {
                            vm.commandSearch(source.query, source.limit)
                        } catch (e: kotlinx.coroutines.CancellationException) {
                            throw e
                        } catch (e: Exception) {
                            return say(CardContent.Failed("Search failed: ${e.message}"))
                        }
                        if (vm.state.value.query != start) return // the user moved on meanwhile
                        shown = Query.Text(source.query)
                        vm.showResults(shown!!, ids) // the grid shows exactly the photos the command will use
                        photos = ids
                        if (photos.isEmpty()) return say(CardContent.Message("Nothing matched “${source.query}”."))
                    }
                }
                AgentPlan.Step.ListAlbums -> say(albumsSummary(albums))
                is AgentPlan.Step.SaveAlbum -> {
                    val existing = albums.firstOrNull { it.name.equals(step.name, ignoreCase = true) } // album names are unique, ignoring case
                    return preview(existing?.let { CommandPreview.Change.AddToAlbum(it) } ?: CommandPreview.Change.NewAlbum(step.name), photos, text, say)
                }
                is AgentPlan.Step.AddToAlbum -> {
                    val album = findAlbum(step.name, albums)
                    val fresh = step.name.trim { it.isWhitespace() || it in "\"'“”" }.replaceFirstChar { it.uppercase() }
                    return preview(album?.let { CommandPreview.Change.AddToAlbum(it) } ?: CommandPreview.Change.NewAlbum(fresh), photos, text, say)
                }
                AgentPlan.Step.Delete -> return preview(CommandPreview.Change.Delete, photos, text, say)
                is AgentPlan.Step.OpenCleanUp -> return say(CardContent.CleanUp(step.kind))
            }
        }
        // A plan that only found photos ("find dogs"): the grid shows them, nothing to confirm.
        vm.update { s -> if (s.card?.content is CardContent.Working) s.copy(card = null) else s }
    }

    /** A preview card, or why there's nothing to confirm (no access, too many). */
    private fun preview(change: CommandPreview.Change, photos: List<Long>, text: String, say: (CardContent) -> Unit) {
        if (vm.state.value.access == Access.NONE) {
            return say(CardContent.Message("Photo Search needs access to your photos for this. Allow it in Settings."))
        }
        val cap = if (change is CommandPreview.Change.Delete) PhotoTools.MAX_TRASH else PhotoTools.MAX_ALBUM_BATCH
        if (photos.size > cap) return say(CardContent.Message("That’s ${photos.size} photos; at most $cap at a time. Select fewer and try again."))
        say(CardContent.Preview(CommandPreview(change, photos, text)))
    }

    /** "these": the grid selection, else the photo whose match card is open, else the results shown (not all photos). */
    private fun commandSelection(): List<Long> {
        val s = vm.state.value
        if (s.selection.isNotEmpty()) return vm.selectedInOrder()
        s.explanation?.let { return listOf(it.id) }
        return if (s.query == null) emptyList() else s.results.orEmpty()
    }

    private fun albumsSummary(albums: List<AlbumInfo>): CardContent.Message {
        if (albums.isEmpty()) return CardContent.Message("You don’t have any albums yet. Try “make an album of my beach photos”.")
        val list = albums.take(12).joinToString(", ") { "${it.name} (${it.count})" }
        val text = if (albums.size == 1) "You have 1 album: $list." else "You have ${albums.size} albums: $list."
        return CardContent.Message(text, albums)
    }

    companion object {
        /** An existing album for a loosely typed name: exact, then prefix, then substring, ignoring case. */
        fun findAlbum(name: String, albums: List<AlbumInfo>): AlbumInfo? {
            val n = name.trim { it.isWhitespace() || it in "\"'“”" }.lowercase()
            if (n.isEmpty()) return null
            return albums.firstOrNull { it.name.lowercase() == n } ?: albums.firstOrNull { it.name.lowercase().startsWith(n) }
                ?: albums.firstOrNull { it.name.lowercase().contains(n) }
        }

        /** Planner kinds → the Clean Up filter that shows them (as on the Mac). */
        fun filterFor(kind: AgentPlan.CleanupKind?): CleanupFilter = when (kind) {
            AgentPlan.CleanupKind.EXACT_DUPLICATE, AgentPlan.CleanupKind.NEAR_DUPLICATE -> CleanupFilter.DUPLICATES
            AgentPlan.CleanupKind.BLURRY -> CleanupFilter.BLURRY
            AgentPlan.CleanupKind.SCREENSHOT, AgentPlan.CleanupKind.MEME -> CleanupFilter.SCREENSHOTS
            AgentPlan.CleanupKind.RECEIPT, AgentPlan.CleanupKind.DOCUMENT, AgentPlan.CleanupKind.WHITEBOARD -> CleanupFilter.DOCUMENTS
            AgentPlan.CleanupKind.ACCIDENTAL, AgentPlan.CleanupKind.DARK, AgentPlan.CleanupKind.OVEREXPOSED -> CleanupFilter.ACCIDENTAL
            null -> CleanupFilter.ALL
        }
    }
}
