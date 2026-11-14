import Foundation

/// Writes `Tagger` keywords into Apple Photos so its own search bar finds them (docs/photos-integration.md).
///
/// Safety: a ledger (keywords.sqlite next to the index) records every keyword we added. We only ever remove keywords
/// in that ledger, never the user's own, and never touch titles or captions. A keyword of ours that disappears from
/// Photos was deleted by the user: it is marked `user_removed` and never re-added. "Remove all" strips every `added`.
/// Only Photos-library photos are tagged; folder photos are skipped.
actor PhotosKeywords {
    struct Status: Sendable, Equatable {
        enum State: Sendable, Equatable { case idle, running, waiting(String), removing, failed(String) }
        var state: State = .idle
        var tagged = 0      // photos carrying keywords we added
        var pending = 0     // Photos-library photos still to (re)tag in this run
    }

    private let db: SQLite
    private let reader: IndexReader
    private let tagger: Tagger
    private var task: Task<Void, Never>?
    private var status = Status()
    private var continuations: [UUID: AsyncStream<Status>.Continuation] = [:]

    /// The ledger's notion of "up to date": vocabulary version + selection settings.
    private var signature: String {
        let s = tagger.settings
        return "v\(tagger.version)/\(s.floor)/\(s.zMin)/\(s.k)/\(s.max)"
    }

    init(directory: URL, reader: IndexReader, tagger: Tagger) throws {
        db = try SQLite(path: directory.appendingPathComponent("keywords.sqlite").path)
        self.reader = reader
        self.tagger = tagger
        try db.execute("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS photo_keywords (
              asset_id TEXT NOT NULL, keyword TEXT NOT NULL, state TEXT NOT NULL CHECK (state IN ('added', 'user_removed')),
              PRIMARY KEY (asset_id, keyword));
            CREATE TABLE IF NOT EXISTS tagged (asset_id TEXT PRIMARY KEY, signature TEXT NOT NULL);
            """)
        status.tagged = try taggedCount()
    }

    func updates() -> AsyncStream<Status> {
        let id = UUID()
        return AsyncStream { c in
            c.yield(status)
            continuations[id] = c
            c.onTermination = { [weak self] _ in Task { await self?.drop(id) } }
        }
    }

    private func drop(_ id: UUID) { continuations[id] = nil }

    private func publish(_ change: (inout Status) -> Void) {
        change(&status)
        for c in continuations.values { c.yield(status) }
    }

    // MARK: - Run

    /// Tags every indexed Photos-library photo that isn't up to date. Safe to call repeatedly (e.g. after indexing).
    func start() {
        guard task == nil else { return }
        task = Task { await run(); task = nil }
    }

    func stop() {
        task?.cancel()
    }

    private func run() async {
        publish { $0.state = .running }
        var launched = false
        defer { if launched { PhotosScripting.quit() } }
        do {
            try await requirePermission()
            let done = try upToDate()
            var after: Int64 = 0
            while !Task.isCancelled {
                let batch = try await reader.embedded(prefix: PhotoRef.assetPrefix, after: after, limit: 50)
                guard let last = batch.last else { break }
                after = last.id
                let todo = batch.filter { done[$0.localID] != signature }
                publish { $0.pending = todo.count }
                guard !todo.isEmpty else { continue }
                try await waitUntilQuiet()
                if !PhotosScripting.isRunning { launched = try await PhotosScripting.launchHidden() || launched }
                for photo in todo where !Task.isCancelled {
                    guard let asset = PhotoRef(localID: photo.localID), case .asset(let id) = asset else { continue }
                    try await write(id, localID: photo.localID, desired: tagger.keywords(photo.vector))
                }
                let tagged = (try? taggedCount()) ?? status.tagged
                publish { $0.tagged = tagged }
            }
            publish { $0.state = .idle; $0.pending = 0 }
        } catch {
            publish { $0.state = .failed(error.localizedDescription) }
        }
    }

    /// One photo: read Photos' keywords, merge with the ledger, write only if the set changed, then record.
    private func write(_ assetID: String, localID: String, desired: [String]) async throws {
        let current: [String]
        do { current = try await blocking { try PhotosScripting.keywords(of: assetID) } }
        catch let e as PhotosScripting.Failure where e.code == -1728 { return }  // deleted in Photos since indexing
        let ledger = try self.ledger(assetID)
        let m = Self.merge(current: current, desired: desired, ours: ledger.added, userRemoved: ledger.removed)
        if m.final != current { try await blocking { try PhotosScripting.setKeywords(m.final, of: assetID) } }
        try db.transaction {
            try db.run("DELETE FROM photo_keywords WHERE asset_id=?", [.text(assetID)])
            for k in m.ours { try db.run("INSERT INTO photo_keywords VALUES (?,?,'added')", [.text(assetID), .text(k)]) }
            for k in m.userRemoved { try db.run("INSERT INTO photo_keywords VALUES (?,?,'user_removed')", [.text(assetID), .text(k)]) }
            try db.run("INSERT OR REPLACE INTO tagged VALUES (?,?)", [.text(localID), .text(signature)])
        }
    }

    struct Merge: Equatable { let final: [String]; let ours: Set<String>; let userRemoved: Set<String> }

    /// Pure merge rule (case-insensitive, as Photos treats keywords):
    /// - ours that are missing from Photos were deleted by the user → user_removed, never re-added
    /// - ours no longer desired are removed; keywords we didn't add are never touched
    /// - a desired keyword the user already had stays theirs (not recorded as ours)
    static func merge(current: [String], desired: [String], ours: Set<String>, userRemoved: Set<String>) -> Merge {
        let present = Set(current.map { $0.lowercased() })
        let removed = userRemoved.union(ours.subtracting(present))
        let stillOurs = ours.intersection(present)
        let want = desired.filter { !removed.contains($0) }
        let wantSet = Set(want)
        let drop = stillOurs.subtracting(wantSet)
        let add = want.filter { !present.contains($0) }
        let final = current.filter { !drop.contains($0.lowercased()) } + add
        return Merge(final: final, ours: stillOurs.subtracting(drop).union(add), userRemoved: removed)
    }

    // MARK: - Remove all

    /// Strips every keyword we added from Photos and forgets the ledger (user removals included).
    func removeAll() async {
        task?.cancel()
        await task?.value
        publish { $0.state = .removing }
        var launched = false
        defer { if launched { PhotosScripting.quit() } }
        do {
            try await requirePermission()
            var byAsset: [String: Set<String>] = [:]
            try db.each("SELECT asset_id, keyword FROM photo_keywords WHERE state='added'") { r in
                byAsset[r[0].string!, default: []].insert(r[1].string!)
            }
            if !byAsset.isEmpty, !PhotosScripting.isRunning { launched = try await PhotosScripting.launchHidden() }
            for (assetID, ours) in byAsset {
                do {
                    let current = try await blocking { try PhotosScripting.keywords(of: assetID) }
                    let kept = current.filter { !ours.contains($0.lowercased()) }
                    if kept != current { try await blocking { try PhotosScripting.setKeywords(kept, of: assetID) } }
                } catch let e as PhotosScripting.Failure where e.code == -1728 {}  // photo gone: nothing to remove
                try db.run("DELETE FROM photo_keywords WHERE asset_id=?", [.text(assetID)])
            }
            try db.execute("DELETE FROM photo_keywords; DELETE FROM tagged;")
            publish { $0.state = .idle; $0.tagged = 0; $0.pending = 0 }
        } catch {
            publish { $0.state = .failed(error.localizedDescription) }
        }
    }

    // MARK: - Helpers

    private func requirePermission() async throws {
        let s = await blockingValue { PhotosScripting.permission(ask: true) }
        // procNotFound: Photos isn't running, so macOS can't say yet; the first event will ask instead.
        guard s == noErr || s == OSStatus(procNotFound) else { throw PhotosScripting.Failure(code: Int(s)) }
    }

    /// Never write while the user is working in Photos: Apple events run on Photos' main thread.
    private func waitUntilQuiet() async throws {
        while await MainActor.run(body: { PhotosScripting.isFrontmost }) {
            publish { $0.state = .waiting(String(localized: "Paused while Photos is open in front")) }
            try await Task.sleep(for: .seconds(5))
        }
        publish { $0.state = .running }
    }

    private func ledger(_ assetID: String) throws -> (added: Set<String>, removed: Set<String>) {
        var added = Set<String>(), removed = Set<String>()
        try db.each("SELECT keyword, state FROM photo_keywords WHERE asset_id=?", [.text(assetID)]) { r in
            if r[1].string == "added" { added.insert(r[0].string!) } else { removed.insert(r[0].string!) }
        }
        return (added, removed)
    }

    private func upToDate() throws -> [String: String] {
        var out: [String: String] = [:]
        try db.each("SELECT asset_id, signature FROM tagged") { r in out[r[0].string!] = r[1].string }
        return out
    }

    private func taggedCount() throws -> Int {
        Int(try db.query("SELECT count(DISTINCT asset_id) FROM photo_keywords WHERE state='added'").first?.first?.int ?? 0)
    }

    /// Apple events block until Photos answers: keep them off the actor's cooperative thread.
    private func blocking<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { c in
            Self.queue.async { c.resume(with: Result { try work() }) }
        }
    }

    private func blockingValue<T: Sendable>(_ work: @escaping @Sendable () -> T) async -> T {
        await withCheckedContinuation { c in Self.queue.async { c.resume(returning: work()) } }
    }

    private static let queue = DispatchQueue(label: "app.photosearch.photos-scripting", qos: .utility)
}
