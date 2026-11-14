import Foundation

/// Where the one search field sends what you typed (docs/mac-app.md "One search field"), in the Mac and iOS apps.
/// Ported from the web pill's rules, web/src/agent.ts `isCommand` and web/src/ask.ts `isQuestion`; deliberately simple,
/// edit freely.
enum Router {
    enum Route: Equatable, Sendable {
        case search     // plain text: "dog on the beach"
        case question   // "what…", a trailing "?": Ask
        case command    // "make an album of…", "delete…": the agent
    }

    /// Commands win over questions, as on the web ("show my albums" is a command, not Ask).
    static func route(_ text: String) -> Route {
        if isCommand(text) { return .command }
        if isQuestion(text) { return .question }
        return .search
    }

    // web/src/ask.ts
    private static let questionStart = re(#"^(how|what|when|where|which|who|why|did|do|does|is|are|was|were|can|could|show me|find)\b"#)

    static func isQuestion(_ text: String) -> Bool {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return t.hasSuffix("?") || matches(questionStart, t)
    }

    // web/src/agent.ts: imperative library commands.
    private static let verbs = re(#"^(make|create|start|build|new)\b.*\balbum\b|^album\s*:|^(add|put|save|move|copy)\b.+\b(to|into|in)\b|^(clean ?up|clean|tidy|declutter|free up)\b|^(delete|trash|remove|get rid of|bin|throw (away|out)|toss|discard|erase)\b|^(restore|undelete|recover|bring (\w+ )?back|undo|un-?trash)\b|^rename\b"#)
    private static let show = re(#"^(show|list|open|view|see)( me)?( all)?( (of )?(my|the))? (albums?|trash|recently deleted|bin)\b|^(albums|recently deleted)$"#)
    private static let need = re(#"(don'?t|do not) (really )?need\b|what can you do"#)
    // App addition: "find duplicates", "show me blurry photos" go to Clean Up rather than Ask (only Clean Up finds these).
    private static let cleanupFind = re(#"^(find|show|list|see)( me)?( all)?( (of )?(my|the))? (exact |identical |near[- ]?)?(dup(e|es|licate|licates)?|copies|bursts?|look-?alikes?|blurry|out of focus|accidental|pocket shots?)\b"#)

    static func isCommand(_ text: String) -> Bool {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return !t.isEmpty && (matches(verbs, t) || matches(show, t) || matches(need, t) || matches(cleanupFind, t))
    }

    /// What to search for when a question can't be answered: "when did I go to the beach?" → "go to the beach".
    /// QueryParser still reads dates and places from what's left.
    static func searchText(forQuestion question: String) -> String {
        var t = question.trimmingCharacters(in: .whitespacesAndNewlines.union(.init(charactersIn: "?!.")))
        for pattern in [#"^(show me|find( me)?)\s+"#,
                        #"^(how many|how often|how|what|when|where|which|who|why)\b\s*"#,
                        #"^(did|do|does|is|are|was|were|have|has|had|can|could)\b\s*"#,
                        #"^(i|we|you|they|there|my|our)\b\s*"#,
                        #"^(any|some|a|an|the)\s+"#] {
            t = t.replacingOccurrences(of: pattern, with: "", options: [.regularExpression, .caseInsensitive])
        }
        let q = cleanQuery(t)
        return q.isEmpty ? question : q
    }

    /// "all of my beach photos" → "beach"; "photos of receipts" → "receipts" (search/mock_agent.py `clean_query`).
    static func cleanQuery(_ s: String) -> String {
        var t = s.trimmingCharacters(in: .whitespacesAndNewlines.union(.init(charactersIn: ".!?\"'“”‘’")))
        for (pattern, with) in [(#"^(all\s+)?(of\s+)?(my|the|our|some|any)\s+"#, ""),
                                (#"^(photos?|pictures?|pics|images?|shots|snaps)\s+(of|from|with|showing|at|in)\s+(my\s+|the\s+)?"#, ""),
                                (#"\s+(photos?|pictures?|pics|images?|shots|snaps|ones)$"#, ""),
                                (#"^(my|the)\s+"#, "")] {
            t = t.replacingOccurrences(of: pattern, with: with, options: [.regularExpression, .caseInsensitive])
        }
        return t.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Helpers

    static func re(_ pattern: String) -> NSRegularExpression {
        try! NSRegularExpression(pattern: pattern, options: [.caseInsensitive])
    }

    static func matches(_ re: NSRegularExpression, _ s: String) -> Bool {
        re.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) != nil
    }

    /// Capture groups of the first match (nil for groups that didn't take part), or nil when there's no match.
    static func groups(_ re: NSRegularExpression, _ s: String) -> [String?]? {
        guard let m = re.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) else { return nil }
        return (0..<m.numberOfRanges).map { i in Range(m.range(at: i), in: s).map { String(s[$0]) } }
    }
}
