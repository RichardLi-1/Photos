package app.photosearch.agent

/**
 * A command turned into tool steps (docs/mac-app.md "Ask and commands"). Steps run in order: [Step.FindPhotos] picks
 * the photos, the next step acts on them. Steps that change the library never run straight away: the executor
 * (ui/Assistant.kt) turns them into a preview card and waits for Confirm. A port of ios/Core/Agent/Planner.swift.
 */
data class AgentPlan(val steps: List<Step> = emptyList(), val reply: String? = null) {
    sealed interface Photos {
        data object Selection : Photos                                // "these", "selected": the grid selection (or the results shown)
        data class Search(val query: String, val limit: Int) : Photos // "beach photos": a normal search, date words included
    }

    /** Clean Up groups the planner can hand off to (search/mock_agent.py KIND_WORDS). */
    enum class CleanupKind(val label: String) {
        EXACT_DUPLICATE("exact duplicates"), NEAR_DUPLICATE("near-duplicates"), BLURRY("blurry photos"),
        OVEREXPOSED("overexposed photos"), DARK("dark photos"), SCREENSHOT("screenshots"), RECEIPT("receipts"),
        DOCUMENT("documents"), WHITEBOARD("whiteboard photos"), MEME("memes"), ACCIDENTAL("accidental shots"),
    }

    sealed interface Step {
        data class FindPhotos(val photos: Photos) : Step         // read-only
        data object ListAlbums : Step                            // read-only
        data class SaveAlbum(val name: String) : Step            // changes: a new album (or the one with this name) with the photos
        data class AddToAlbum(val name: String) : Step           // changes: an existing album, matched loosely; a new one if none matches
        data object Delete : Step                                // changes: to the system trash, after Confirm and the system's own dialog
        data class OpenCleanUp(val kind: CleanupKind?) : Step    // hand-off to the Clean Up screen
    }

    companion object {
        fun say(reply: String) = AgentPlan(reply = reply)
    }
}

/** What a planner may know besides the text. */
data class PlannerContext(val selectionCount: Int = 0, val albumNames: List<String> = emptyList())

/**
 * Text → plan. [RulePlanner] always works. A model-based planner (an on-device LLM turning text into the same steps)
 * can implement this later; the executor and the preview/confirm rule stay the same whichever planner is used.
 */
interface Planner {
    suspend fun plan(text: String, context: PlannerContext): AgentPlan
}

/** Keyword/regex intents, no model (a port of search/mock_agent.py `RulePlanner`, trimmed to what the apps can do). */
class RulePlanner : Planner {
    companion object {
        const val ALBUM_LIMIT = 30   // mock_agent.py ALBUM_N
        const val DELETE_LIMIT = 24  // TRASH_QUERY_N
        const val FIND_LIMIT = 60    // FIND_N

        const val HELP = "I can make albums (“make an album of my beach photos called Summer”), add photos to them " +
            "(“add these to Summer”), move photos to the trash (“delete these”, “delete blurry screenshots”) and open " +
            "Clean Up (“find duplicates”). Anything that changes your library shows a preview first and waits for Confirm."
        const val CANT = "I can’t do that yet. I can make albums, add photos to them, delete photos and open Clean Up. " +
            "Try “make an album of these”."
        const val TRASH = "Deleted photos stay in the trash for 30 days. Open your gallery app’s trash to restore them, or to empty it."
        const val ALBUM_EDIT = "Renaming and deleting albums isn’t available yet."
        const val ALBUM_REMOVE = "Taking photos out of an album isn’t available yet."
        const val WHAT_ALBUM = "What should go in it? Try “make an album of my beach photos”."
        const val WHICH_PHOTOS = "Which photos? Select some first and say “delete these”, or try “delete blurry screenshots”."
        fun openAlbum(name: String) = "Opening an album by name isn’t available yet. Say “show my albums” and tap “$name”."

        private val kindWords = listOf( // order matters: near-duplicates before duplicates
            AgentPlan.CleanupKind.NEAR_DUPLICATE to """near[- ]?dup\w*|similar|bursts?|look-?alikes?|almost (the )?same""",
            AgentPlan.CleanupKind.EXACT_DUPLICATE to """exact\w*|identical|dup(e|es|licate|licates)?\b|copies""",
            AgentPlan.CleanupKind.BLURRY to """blur\w*|out of focus|shaky""",
            AgentPlan.CleanupKind.OVEREXPOSED to """over-?exposed|too bright|washed[- ]out|blown[- ]out""",
            AgentPlan.CleanupKind.DARK to """dark|under-?exposed""",
            AgentPlan.CleanupKind.SCREENSHOT to """screen ?shots?|screen ?caps?""",
            AgentPlan.CleanupKind.RECEIPT to """receipts?""",
            AgentPlan.CleanupKind.DOCUMENT to """documents?|paperwork""",
            AgentPlan.CleanupKind.WHITEBOARD to """white ?boards?""",
            AgentPlan.CleanupKind.MEME to """memes?""",
            AgentPlan.CleanupKind.ACCIDENTAL to """accident\w*|pocket shots?|by mistake""",
        )

        private val pronoun = Router.re("""^(all )?(of )?(these|those|them|this|it|this one|that|selected|the selected( ones| photos)?|my selection|the selection|the results|the ones shown|(these|those|the) (photos|pictures|pics|results|ones))$""")
        private const val DELETE_VERB = """\b(delete|trash|remove|get rid of|bin|throw (away|out)|toss|discard|erase)\b"""
        private const val CLEAN_VERB = """\b(clean ?up|clean|tidy( up)?|declutter|free up|sort out)\b"""
        private const val NOT_NEEDED = """(don'?t|do not|won'?t) (really )?need|unneeded|unnecessary|\bjunk\b|clutter"""
        private val library = Router.re("""^(my |the )?(library|photos|camera roll|phone|mac)$""")
        private const val Q = """[\"“']?"""
        private const val E = """[\"”']?"""

        private val cache = HashMap<String, Regex>()
        private fun rx(pattern: String): Regex = synchronized(cache) { cache.getOrPut(pattern) { Router.re(pattern) } }
        private fun has(pattern: String, s: String) = rx(pattern).containsMatchIn(s)
        private fun match(pattern: String, s: String): List<String?>? = Router.groups(rx(pattern), s)

        /** "make an album of beach photos called Summer" → ("Summer", "beach photos"); "album: Japan" → ("Japan", null). */
        fun albumRequest(t: String): Pair<String?, String?> {
            Router.groups(rx("""^\s*album\s*:\s*(.+)$"""), t)?.get(1)?.let { return it.trim() to null }
            val r = rx("""\balbum\b""").find(t) ?: return null to null
            var before = t.substring(0, r.range.first)
            var after = t.substring(r.range.last + 1)
            var name: String? = null
            val called = rx("""\b(called|named|titled)\s+[\"“']?(.+?)[\"”']?(?=\s+(with|of|from|using|for|containing)\b|$)""")
            val m = called.find(after)
            val quotedGroups = Router.groups(rx("""[\"“']([^\"”']+)[\"”']"""), t)
            if (m != null && m.groups[2] != null) {
                name = m.groups[2]!!.value
                after = after.removeRange(m.range)
            } else if (quotedGroups != null && quotedGroups[0] != null && quotedGroups[1] != null) {
                val whole = quotedGroups[0]!!
                name = quotedGroups[1]
                before = before.replace(whole, "")
                after = after.replace(whole, "")
            }
            Router.groups(rx("""\b(of|with|from|for|using|containing)\s+(.+)$"""), after)?.get(2)?.let { return name to it }
            var adjective = rx("""^.*?\b(make|create|start|build)\b\s*(me\s+|us\s+)?""").replace(before, "")
            adjective = adjective.trim(' ', '\t')
            adjective = rx("""^(an?|the|my)\s+""").replace(adjective, "")
            adjective = rx("""^new\s*""").replace(adjective, "")
            adjective = adjective.trim(' ', '\t')
            return name to adjective.ifEmpty { null }
        }
    }

    override suspend fun plan(text: String, context: PlannerContext): AgentPlan = planNow(text)

    /** The same as [plan], without suspending (the rules need no I/O). */
    fun planNow(text: String): AgentPlan {
        val t = text.split(Regex("\\s+")).filter { it.isNotEmpty() }.joinToString(" ").trim('.', '!', ' ')
        val low = t.lowercase()

        if (low.isEmpty() || has("""^(help|\?|commands)$|what can you do|what do you do|how does this work|what can i say""", low)) {
            return AgentPlan.say(HELP)
        }
        if (has("""^(undo|undo (that|it|this)|revert( that)?|never ?mind|put (it|them) back|take that back)$""", low) ||
            has("""\b(restore|undelete|recover|bring (\w+ )?back|un-?trash)\b""", low) ||
            has("""\b(empty|purge|clear)\b.*\b(trash|recently deleted|bin)\b|permanently delete""", low) ||
            has("""^((show|open|view|see|list|what'?s in)( me)?( (my|the))? (trash|recently deleted|bin|deleted( photos)?)|trash|recently deleted)$""", low)
        ) {
            return AgentPlan.say(TRASH)
        }
        if (has("""^rename\b""", low) ||
            has("""^(delete|remove|trash) (the |my )?album\b""", low) || has("""^(delete|remove|trash) (the |my )?.+ album$""", low)
        ) {
            return AgentPlan.say(ALBUM_EDIT)
        }
        match("""^(remove|take) (.+?) (out of|from) (the |my )?(album )?$Q(.+?)$E( album)?$""", t)?.let { g ->
            val place = g[6]
            if (place != null && !Router.matches(library, place)) return AgentPlan.say(ALBUM_REMOVE)
        }
        if (has("""^((show|list|open|see|view|browse)( me)?( all)?( (of )?(my|the))? albums|(my )?albums)$""", low)) {
            return AgentPlan(listOf(AgentPlan.Step.ListAlbums))
        }
        (match("""^(show|open|view|see)( me)?( (my|the))? album[: ]+$Q(.+?)$E$""", t)
            ?: match("""^(show|open|view)( me)?( (my|the))? $Q(.+?)$E album$""", t))?.get(5)?.let { name ->
            return AgentPlan.say(openAlbum(name))
        }
        match("""^(put|add|save|move|copy) (.+?) (in|into|to) (a )?new album( (called|named) $Q(.+?)$E)?$""", t)?.let { g ->
            return createAlbum(g[7], g[2])
        }
        if (has("""\b(make|create|start|build|new)\b.*\balbum\b""", low) || has("""^album\s*:""", low)) {
            val (name, source) = albumRequest(t)
            return createAlbum(name, source)
        }
        match("""^(add|put|save|move|copy) (.+?) (to|into|in) (the |my )?(album )?$Q(.+?)$E( album)?$""", t)?.let { g ->
            val source = g[2]
            val album = g[6]
            if (source != null && album != null) {
                if (has("""^(the )?(trash|bin|recently deleted)$""", album.lowercase())) return delete(source)
                return AgentPlan(listOf(AgentPlan.Step.FindPhotos(photos(source, ALBUM_LIMIT)), AgentPlan.Step.AddToAlbum(album)))
            }
        }

        val kind = kindWords.firstOrNull { has("""\b(""" + it.second + ")", low) }?.first
        val deleting = has(DELETE_VERB, low)
        val cleaning = has(CLEAN_VERB, low)
        val unneeded = has(NOT_NEEDED, low)
        val looking = has("""^(find|show|list|see)\b""", low)
        if ((kind == AgentPlan.CleanupKind.EXACT_DUPLICATE || kind == AgentPlan.CleanupKind.NEAR_DUPLICATE) &&
            (deleting || cleaning || unneeded || looking)
        ) {
            return AgentPlan(listOf(AgentPlan.Step.OpenCleanUp(kind))) // duplicates need Clean Up's grouping; a search can't find them
        }
        if (kind != null && !deleting && (cleaning || unneeded || looking)) return AgentPlan(listOf(AgentPlan.Step.OpenCleanUp(kind)))
        if (!deleting && (cleaning || unneeded)) return AgentPlan(listOf(AgentPlan.Step.OpenCleanUp(null)))
        if (deleting) {
            var target = rx("^.*?$DELETE_VERB\\s*").replace(t, "")
            target = rx("""^(all\s+)?(of\s+)?""").replace(target, "")
            target = rx("""\s+(from|in|out of) (my |the )?(library|photos|camera roll|phone|mac)$""").replace(target, "")
            return delete(target)
        }
        match("""^(show|find|search|look for|get|display)( me)?( for)? (.+)$""", t)?.get(4)?.let { what ->
            val query = Router.cleanQuery(what)
            if (query.isNotEmpty()) return AgentPlan(listOf(AgentPlan.Step.FindPhotos(AgentPlan.Photos.Search(query, FIND_LIMIT))))
        }
        return AgentPlan.say(CANT)
    }

    // ---------------------------------------------------------------- intents

    private fun createAlbum(name: String?, source: String?): AgentPlan {
        val photos = photos(source ?: name ?: "", ALBUM_LIMIT)
        if (photos is AgentPlan.Photos.Search && photos.query.isEmpty()) return AgentPlan.say(WHAT_ALBUM)
        val fallback = when (photos) {
            is AgentPlan.Photos.Search -> photos.query.replaceFirstChar { it.uppercase() }
            AgentPlan.Photos.Selection -> "New Album"
        }
        val title = name?.trim()?.takeIf { it.isNotEmpty() }?.take(100) ?: fallback
        return AgentPlan(listOf(AgentPlan.Step.FindPhotos(photos), AgentPlan.Step.SaveAlbum(title)))
    }

    private fun delete(target: String): AgentPlan {
        val photos = photos(target, DELETE_LIMIT)
        if (photos is AgentPlan.Photos.Search && photos.query.isEmpty()) return AgentPlan.say(WHICH_PHOTOS)
        return AgentPlan(listOf(AgentPlan.Step.FindPhotos(photos), AgentPlan.Step.Delete))
    }

    /** "these" → the selection; anything else → a search for it. An empty phrase also means the selection. */
    private fun photos(phrase: String, limit: Int): AgentPlan.Photos {
        val p = phrase.trim()
        if (p.isEmpty() || Router.matches(pronoun, p)) return AgentPlan.Photos.Selection
        return AgentPlan.Photos.Search(Router.cleanQuery(p), limit)
    }
}
