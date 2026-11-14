import Foundation

/// A command turned into tool steps (docs/mac-app.md "Ask and commands"). Steps run in order: `findPhotos` picks the
/// photos, the next step acts on them. Steps that change the library never run straight away: the executor
/// (Assistant.swift) turns them into a preview card and waits for Confirm.
struct AgentPlan: Equatable, Sendable {
    enum Photos: Equatable, Sendable {
        case selection                       // "these", "selected": the grid selection (or the results shown)
        case search(String, limit: Int)      // "beach photos": a normal search, QueryParser filters included
    }

    /// Clean Up groups the planner can hand off to (search/mock_agent.py KIND_WORDS).
    enum CleanupKind: String, CaseIterable, Sendable {
        case exactDuplicate, nearDuplicate, blurry, overexposed, dark, screenshot, receipt, document, whiteboard, meme, accidental

        var label: String {
            switch self {
            case .exactDuplicate: String(localized: "exact duplicates")
            case .nearDuplicate: String(localized: "near-duplicates")
            case .blurry: String(localized: "blurry photos")
            case .overexposed: String(localized: "overexposed photos")
            case .dark: String(localized: "dark photos")
            case .screenshot: String(localized: "screenshots")
            case .receipt: String(localized: "receipts")
            case .document: String(localized: "documents")
            case .whiteboard: String(localized: "whiteboard photos")
            case .meme: String(localized: "memes")
            case .accidental: String(localized: "accidental shots")
            }
        }
    }

    enum Step: Equatable, Sendable {
        case findPhotos(Photos)              // read-only
        case listAlbums                      // read-only
        case saveAlbum(name: String)         // changes: a new album (or the one with exactly this name) with the photos
        case addToAlbum(name: String)        // changes: an existing album, matched loosely; a new one if none matches
        case delete                          // changes: to Recently Deleted, after Confirm and the system's own confirmation
        case openCleanUp(CleanupKind?)       // hand-off to the Clean Up section
    }

    var steps: [Step] = []
    var reply: String?                       // said instead of running anything: help, "can't yet", a question back

    static func say(_ reply: String) -> AgentPlan { AgentPlan(reply: reply) }
}

/// What a planner may know besides the text.
struct PlannerContext: Sendable {
    var selectionCount = 0
    var albumNames: [String] = []
}

/// Text → plan. `RulePlanner` always works; `FoundationModelsPlanner` (FoundationModelsPlanner.swift) uses Apple's
/// on-device model where the SDK and the device have it (iOS / macOS 26+ with Apple Intelligence) and falls back to
/// `RulePlanner` otherwise. The executor and the preview/confirm rule stay the same whichever planner is used.
protocol Planner: Sendable {
    func plan(_ text: String, context: PlannerContext) async -> AgentPlan
}

/// Keyword/regex intents, no model (a port of search/mock_agent.py `RulePlanner`, trimmed to what the apps can do).
struct RulePlanner: Planner {
    static let albumLimit = 30, deleteLimit = 24, findLimit = 60   // mock_agent.py ALBUM_N, TRASH_QUERY_N, FIND_N

    static let help = String(localized: "I can make albums (“make an album of my beach photos called Summer”), add photos to them (“add these to Summer”), move photos to Recently Deleted (“delete these”, “delete blurry screenshots”) and open Clean Up (“find duplicates”). Anything that changes your library shows a preview first and waits for Confirm.")
    static let cant = String(localized: "I can’t do that yet. I can make albums, add photos to them, delete photos and open Clean Up. Try “make an album of these”.")

    private static let kindWords: [(AgentPlan.CleanupKind, String)] = [  // order matters: near-duplicates before duplicates
        (.nearDuplicate, #"near[- ]?dup\w*|similar|bursts?|look-?alikes?|almost (the )?same"#),
        (.exactDuplicate, #"exact\w*|identical|dup(e|es|licate|licates)?\b|copies"#),
        (.blurry, #"blur\w*|out of focus|shaky"#),
        (.overexposed, #"over-?exposed|too bright|washed[- ]out|blown[- ]out"#),
        (.dark, #"dark|under-?exposed"#),
        (.screenshot, #"screen ?shots?|screen ?caps?"#),
        (.receipt, #"receipts?"#),
        (.document, #"documents?|paperwork"#),
        (.whiteboard, #"white ?boards?"#),
        (.meme, #"memes?"#),
        (.accidental, #"accident\w*|pocket shots?|by mistake"#),
    ]

    private static let pronoun = Router.re(#"^(all )?(of )?(these|those|them|this|it|this one|that|selected|the selected( ones| photos)?|my selection|the selection|the results|the ones shown|(these|those|the) (photos|pictures|pics|results|ones))$"#)
    private static let deleteVerb = #"\b(delete|trash|remove|get rid of|bin|throw (away|out)|toss|discard|erase)\b"#
    private static let cleanVerb = #"\b(clean ?up|clean|tidy( up)?|declutter|free up|sort out)\b"#
    private static let notNeeded = #"(don'?t|do not|won'?t) (really )?need|unneeded|unnecessary|\bjunk\b|clutter"#
    private static let library = Router.re(#"^(my |the )?(library|photos|camera roll|phone|mac)$"#)
    private static let q = #"[\"“']?"#, qEnd = #"[\"”']?"#

    func plan(_ text: String, context: PlannerContext) async -> AgentPlan {
        let t = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            .trimmingCharacters(in: .init(charactersIn: ".! "))
        let low = t.lowercased()
        let q = Self.q, e = Self.qEnd

        if low.isEmpty || has(#"^(help|\?|commands)$|what can you do|what do you do|how does this work|what can i say"#, low) {
            return .say(Self.help)
        }
        if has(#"^(undo|undo (that|it|this)|revert( that)?|never ?mind|put (it|them) back|take that back)$"#, low)
            || has(#"\b(restore|undelete|recover|bring (\w+ )?back|un-?trash)\b"#, low)
            || has(#"\b(empty|purge|clear)\b.*\b(trash|recently deleted|bin)\b|permanently delete"#, low)
            || has(#"^((show|open|view|see|list|what'?s in)( me)?( (my|the))? (trash|recently deleted|bin|deleted( photos)?)|trash|recently deleted)$"#, low) {
            return .say(String(localized: "Deleted photos stay in Recently Deleted in Photos for 30 days. Open Photos to recover them, or to empty it."))
        }
        if has(#"^rename\b"#, low)
            || has(#"^(delete|remove|trash) (the |my )?album\b"#, low) || has(#"^(delete|remove|trash) (the |my )?.+ album$"#, low) {
            return .say(String(localized: "Renaming and deleting albums isn’t available here yet. You can do it in Photos."))
        }
        if let g = match(#"^(remove|take) (.+?) (out of|from) (the |my )?(album )?\#(q)(.+?)\#(e)( album)?$"#, t), let place = g[6],
           !Router.matches(Self.library, place) {
            return .say(String(localized: "Taking photos out of an album isn’t available here yet. You can do it in Photos."))
        }
        if has(#"^((show|list|open|see|view|browse)( me)?( all)?( (of )?(my|the))? albums|(my )?albums)$"#, low) {
            return AgentPlan(steps: [.listAlbums])
        }
        if let g = match(#"^(show|open|view|see)( me)?( (my|the))? album[: ]+\#(q)(.+?)\#(e)$"#, t) ?? match(#"^(show|open|view)( me)?( (my|the))? \#(q)(.+?)\#(e) album$"#, t),
           let name = g[5] {
            return .say(String(localized: "Opening albums isn’t available here yet. “\(name)” is in Photos."))
        }
        if let g = match(#"^(put|add|save|move|copy) (.+?) (in|into|to) (a )?new album( (called|named) \#(q)(.+?)\#(e))?$"#, t) {
            return createAlbum(name: g[7], source: g[2])
        }
        if has(#"\b(make|create|start|build|new)\b.*\balbum\b"#, low) || has(#"^album\s*:"#, low) {
            let (name, source) = Self.albumRequest(t)
            return createAlbum(name: name, source: source)
        }
        if let g = match(#"^(add|put|save|move|copy) (.+?) (to|into|in) (the |my )?(album )?\#(q)(.+?)\#(e)( album)?$"#, t),
           let source = g[2], let album = g[6] {
            if has(#"^(the )?(trash|bin|recently deleted)$"#, album.lowercased()) { return delete(source) }
            return AgentPlan(steps: [.findPhotos(photos(source, limit: Self.albumLimit)), .addToAlbum(name: album)])
        }

        let kind = Self.kindWords.first { has(#"\b("# + $0.1 + ")", low) }?.0
        let deleting = has(Self.deleteVerb, low), cleaning = has(Self.cleanVerb, low), unneeded = has(Self.notNeeded, low)
        let looking = has(#"^(find|show|list|see)\b"#, low)
        if let kind, kind == .exactDuplicate || kind == .nearDuplicate, deleting || cleaning || unneeded || looking {
            return AgentPlan(steps: [.openCleanUp(kind)])  // duplicates need Clean Up's grouping; a search can't find them
        }
        if let kind, !deleting, cleaning || unneeded || looking { return AgentPlan(steps: [.openCleanUp(kind)]) }
        if !deleting, cleaning || unneeded { return AgentPlan(steps: [.openCleanUp(nil)]) }
        if deleting {
            var target = t.replacingOccurrences(of: "^.*?" + Self.deleteVerb + #"\s*"#, with: "", options: [.regularExpression, .caseInsensitive])
            target = target.replacingOccurrences(of: #"^(all\s+)?(of\s+)?"#, with: "", options: [.regularExpression, .caseInsensitive])
            target = target.replacingOccurrences(of: #"\s+(from|in|out of) (my |the )?(library|photos|camera roll|phone|mac)$"#, with: "",
                                                 options: [.regularExpression, .caseInsensitive])
            return delete(target)
        }
        if let g = match(#"^(show|find|search|look for|get|display)( me)?( for)? (.+)$"#, t), let what = g[4] {
            let query = Router.cleanQuery(what)
            if !query.isEmpty { return AgentPlan(steps: [.findPhotos(.search(query, limit: Self.findLimit))]) }
        }
        return .say(Self.cant)
    }

    // MARK: - Intents

    private func createAlbum(name: String?, source: String?) -> AgentPlan {
        let photos = photos(source ?? name ?? "", limit: Self.albumLimit)
        if case .search(let query, _) = photos, query.isEmpty {
            return .say(String(localized: "What should go in it? Try “make an album of my beach photos”."))
        }
        let fallback: String
        switch photos {
        case .search(let query, _): fallback = query.prefix(1).uppercased() + query.dropFirst()
        case .selection: fallback = String(localized: "New Album")
        }
        let name = (name?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap { $0.isEmpty ? nil : String($0.prefix(100)) } ?? fallback
        return AgentPlan(steps: [.findPhotos(photos), .saveAlbum(name: name)])
    }

    private func delete(_ target: String) -> AgentPlan {
        let photos = photos(target, limit: Self.deleteLimit)
        if case .search(let query, _) = photos, query.isEmpty {
            return .say(String(localized: "Which photos? Select some first and say “delete these”, or try “delete blurry screenshots”."))
        }
        return AgentPlan(steps: [.findPhotos(photos), .delete])
    }

    /// "these" → the selection; anything else → a search for it. An empty phrase also means the selection.
    private func photos(_ phrase: String, limit: Int) -> AgentPlan.Photos { Self.photos(phrase, limit: limit) }

    static func photos(_ phrase: String, limit: Int) -> AgentPlan.Photos {
        let p = phrase.trimmingCharacters(in: .whitespacesAndNewlines)
        if p.isEmpty || Router.matches(Self.pronoun, p) { return .selection }
        return .search(Router.cleanQuery(p), limit: limit)
    }

    /// "make an album of beach photos called Summer" → ("Summer", "beach photos"); "album: Japan" → ("Japan", nil).
    static func albumRequest(_ t: String) -> (name: String?, source: String?) {
        if let g = Router.groups(Router.re(#"^\s*album\s*:\s*(.+)$"#), t), let name = g[1] {
            return (name.trimmingCharacters(in: .whitespaces), nil)
        }
        guard let r = t.range(of: #"\balbum\b"#, options: [.regularExpression, .caseInsensitive]) else { return (nil, nil) }
        var before = String(t[..<r.lowerBound]), after = String(t[r.upperBound...])
        var name: String?
        let called = Router.re(#"\b(called|named|titled)\s+[\"“']?(.+?)[\"”']?(?=\s+(with|of|from|using|for|containing)\b|$)"#)
        if let m = called.firstMatch(in: after, range: NSRange(after.startIndex..., in: after)),
           let n = Range(m.range(at: 2), in: after), let whole = Range(m.range, in: after) {
            name = String(after[n])
            after.removeSubrange(whole)
        } else if let g = Router.groups(Router.re(#"[\"“']([^\"”']+)[\"”']"#), t), let whole = g[0], let quoted = g[1] {
            name = quoted
            before = before.replacingOccurrences(of: whole, with: "")
            after = after.replacingOccurrences(of: whole, with: "")
        }
        if let g = Router.groups(Router.re(#"\b(of|with|from|for|using|containing)\s+(.+)$"#), after), let source = g[2] {
            return (name, source)
        }
        var adjective = before.replacingOccurrences(of: #"^.*?\b(make|create|start|build)\b\s*(me\s+|us\s+)?"#, with: "",
                                                    options: [.regularExpression, .caseInsensitive])
        adjective = adjective.trimmingCharacters(in: .whitespaces)
            .replacingOccurrences(of: #"^(an?|the|my)\s+"#, with: "", options: [.regularExpression, .caseInsensitive])
            .replacingOccurrences(of: #"^new\s*"#, with: "", options: [.regularExpression, .caseInsensitive])
            .trimmingCharacters(in: .whitespaces)
        return (name, adjective.isEmpty ? nil : adjective)
    }

    // MARK: - Helpers

    private func has(_ pattern: String, _ s: String) -> Bool {
        s.range(of: pattern, options: [.regularExpression, .caseInsensitive]) != nil
    }

    private func match(_ pattern: String, _ s: String) -> [String?]? { Router.groups(Router.re(pattern), s) }
}
