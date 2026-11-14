package app.photosearch.agent

/**
 * Where the one search field sends what you typed (docs/mac-app.md "One search field"). A port of
 * ios/Core/Agent/Router.swift (itself from web/src/agent.ts `isCommand` and web/src/ask.ts `isQuestion`): keep the
 * regexes identical to the Swift ones.
 */
object Router {
    enum class Route {
        SEARCH,   // plain text: "dog on the beach"
        QUESTION, // "what…", a trailing "?": Ask
        COMMAND,  // "make an album of…", "delete…": the agent
    }

    /** Commands win over questions, as on the web ("show my albums" is a command, not Ask). */
    fun route(text: String): Route = when {
        isCommand(text) -> Route.COMMAND
        isQuestion(text) -> Route.QUESTION
        else -> Route.SEARCH
    }

    // web/src/ask.ts
    private val questionStart = re("""^(how|what|when|where|which|who|why|did|do|does|is|are|was|were|can|could|show me|find)\b""")

    fun isQuestion(text: String): Boolean {
        val t = text.trim()
        return t.endsWith("?") || matches(questionStart, t)
    }

    // web/src/agent.ts: imperative library commands.
    private val verbs = re("""^(make|create|start|build|new)\b.*\balbum\b|^album\s*:|^(add|put|save|move|copy)\b.+\b(to|into|in)\b|^(clean ?up|clean|tidy|declutter|free up)\b|^(delete|trash|remove|get rid of|bin|throw (away|out)|toss|discard|erase)\b|^(restore|undelete|recover|bring (\w+ )?back|undo|un-?trash)\b|^rename\b""")
    private val show = re("""^(show|list|open|view|see)( me)?( all)?( (of )?(my|the))? (albums?|trash|recently deleted|bin)\b|^(albums|recently deleted)$""")
    private val need = re("""(don'?t|do not) (really )?need\b|what can you do""")
    // App addition: "find duplicates", "show me blurry photos" go to Clean Up rather than Ask (only Clean Up finds these).
    private val cleanupFind = re("""^(find|show|list|see)( me)?( all)?( (of )?(my|the))? (exact |identical |near[- ]?)?(dup(e|es|licate|licates)?|copies|bursts?|look-?alikes?|blurry|out of focus|accidental|pocket shots?)\b""")

    fun isCommand(text: String): Boolean {
        val t = text.trim()
        return t.isNotEmpty() && (matches(verbs, t) || matches(show, t) || matches(need, t) || matches(cleanupFind, t))
    }

    private val questionPrefixes = listOf(
        """^(show me|find( me)?)\s+""",
        """^(how many|how often|how|what|when|where|which|who|why)\b\s*""",
        """^(did|do|does|is|are|was|were|have|has|had|can|could)\b\s*""",
        """^(i|we|you|they|there|my|our)\b\s*""",
        """^(any|some|a|an|the)\s+""",
    ).map(::re)

    /**
     * What to search for when a question can't be answered: "when did I go to the beach?" → "go to the beach".
     * DateParser still reads dates from what's left.
     */
    fun searchText(question: String): String {
        var t = question.trim { it.isWhitespace() || it in "?!." }
        for (p in questionPrefixes) t = p.replace(t, "")
        val q = cleanQuery(t)
        return q.ifEmpty { question }
    }

    private val cleanPatterns = listOf(
        """^(all\s+)?(of\s+)?(my|the|our|some|any)\s+""",
        """^(photos?|pictures?|pics|images?|shots|snaps)\s+(of|from|with|showing|at|in)\s+(my\s+|the\s+)?""",
        """\s+(photos?|pictures?|pics|images?|shots|snaps|ones)$""",
        """^(my|the)\s+""",
    ).map(::re)

    /** "all of my beach photos" → "beach"; "photos of receipts" → "receipts" (search/mock_agent.py `clean_query`). */
    fun cleanQuery(s: String): String {
        var t = s.trim { it.isWhitespace() || it in ".!?\"'“”‘’" }
        for (p in cleanPatterns) t = p.replace(t, "")
        return t.trim()
    }

    // ---------------------------------------------------------------- helpers

    /** Case-insensitive, like NSRegularExpression(.caseInsensitive). Kotlin adds UNICODE_CASE with IGNORE_CASE. */
    fun re(pattern: String) = Regex(pattern, RegexOption.IGNORE_CASE)

    fun matches(re: Regex, s: String) = re.containsMatchIn(s)

    /** Capture groups of the first match (null for groups that didn't take part), or null when there's no match. */
    fun groups(re: Regex, s: String): List<String?>? {
        val m = re.find(s) ?: return null
        return List(m.groups.size) { m.groups[it]?.value }
    }
}
