import Observation
import Photos
import SwiftUI

/// Which groups Clean Up shows.
enum CleanupFilter: String, CaseIterable, Identifiable {
    case all, duplicates, blurry, screenshots, documents, accidental
    var id: String { rawValue }

    /// The closest filter for a command's kind ("delete blurry photos" → Blurry). Kinds Clean Up doesn't group on iOS
    /// (dark, overexposed, memes) show everything.
    init(_ kind: AgentPlan.CleanupKind?) {
        switch kind {
        case .exactDuplicate?, .nearDuplicate?: self = .duplicates
        case .blurry?: self = .blurry
        case .screenshot?: self = .screenshots
        case .receipt?, .document?, .whiteboard?: self = .documents
        case .accidental?: self = .accidental
        default: self = .all
        }
    }

    var title: String {
        switch self {
        case .all: String(localized: "All")
        case .duplicates: String(localized: "Duplicates")
        case .blurry: String(localized: "Blurry")
        case .screenshots: String(localized: "Screenshots")
        case .documents: String(localized: "Documents")
        case .accidental: String(localized: "Accidental")
        }
    }

    func includes(_ kind: CleanupKind) -> Bool {
        switch self {
        case .all: true
        case .duplicates: kind.isLookAlike
        case .blurry: kind == .blurry
        case .screenshots: kind == .screenshot
        case .documents: kind == .document
        case .accidental: kind == .accidental
        }
    }
}

extension CleanupKind {
    var title: String {
        switch self {
        case .exactDuplicate: String(localized: "Exact Duplicates")
        case .nearDuplicate: String(localized: "Near-Duplicates")
        case .blurry: String(localized: "Blurry")
        case .screenshot: String(localized: "Screenshots")
        case .document: String(localized: "Documents and Receipts")
        case .accidental: String(localized: "Accidental Shots")
        }
    }

    var symbol: String {
        switch self {
        case .exactDuplicate: "doc.on.doc"
        case .nearDuplicate: "square.on.square"
        case .blurry: "camera.metering.unknown"
        case .screenshot: "iphone"
        case .document: "doc.text"
        case .accidental: "hand.raised"
        }
    }
}

/// State of Clean Up (docs/mac-app.md "Clean up", the iOS twin of the Mac's CleanUpModel): the groups, which photos
/// the user keeps, and the background stats pass. Nothing is deleted until the user taps Delete, and then only through
/// PhotoKit: iOS asks first, and photos stay in Recently Deleted for 30 days.
@MainActor @Observable
final class CleanUpModel {
    private(set) var groups: [CleanupGroup] = []
    private(set) var status = Cleanup.Status()
    private(set) var loading = false
    private(set) var loaded = false
    private(set) var failure: String?
    private(set) var deleting: String?   // the group being deleted
    var filter: CleanupFilter = .all
    var visible = false
    /// Photos the user keeps, per group (absent = the defaults: look-alikes keep the pre-selected best photo,
    /// single-photo groups keep everything, so nothing is marked on a guess).
    private var kept: [String: Set<Int64>] = [:]
    private var stale = true
    private var subscribed = false
    private let services: AppServices

    init(services: AppServices) { self.services = services }

    var visibleGroups: [CleanupGroup] { groups.filter { filter.includes($0.kind) } }

    // MARK: - Loading

    /// After each indexing pass: measure the new photos in the background (the pass waits while indexing runs).
    func indexingFinished() {
        stale = true
        Task {
            guard let c = try? await services.cleanup() else { return }
            subscribe(c)
            await c.start()
        }
    }

    /// The screen opened: compute the groups if anything changed since last time.
    func appear() {
        visible = true
        guard stale || !loaded else { return }
        Task { await reload() }
    }

    func reload() async {
        guard !loading else { return }
        loading = true
        failure = nil
        defer { loading = false }
        do {
            let c = try await services.cleanup()
            subscribe(c)
            await c.start()  // no-op while running; otherwise picks up photos added since the last pass
            stale = false
            apply(try await c.groups())
            loaded = true
        } catch {
            failure = error.localizedDescription
        }
    }

    private func subscribe(_ c: Cleanup) {
        guard !subscribed else { return }
        subscribed = true
        Task { [weak self] in
            for await s in await c.updates() {
                guard let self else { return }
                let finished = s.state == .finished && self.status.state != .finished
                self.status = s
                if finished {
                    self.stale = true
                    if self.visible { await self.reload() }
                }
            }
        }
    }

    /// New groups; the user's choices survive for groups whose photos didn't change.
    private func apply(_ new: [CleanupGroup]) {
        let before = Dictionary(groups.map { ($0.id, Set($0.photos.map(\.id))) }, uniquingKeysWith: { a, _ in a })
        let after = Dictionary(new.map { ($0.id, Set($0.photos.map(\.id))) }, uniquingKeysWith: { a, _ in a })
        kept = kept.filter { id, _ in before[id] != nil && before[id] == after[id] }
        groups = new
    }

    // MARK: - Choosing

    private func keptSet(_ g: CleanupGroup) -> Set<Int64> {
        if let s = kept[g.id] { return s }
        return g.kind.isLookAlike ? Set(g.keep.map { [$0] } ?? []) : Set(g.photos.map(\.id))
    }

    func isKept(_ hit: SearchHit, in g: CleanupGroup) -> Bool { keptSet(g).contains(hit.id) }

    func toggle(_ hit: SearchHit, in g: CleanupGroup) {
        var s = keptSet(g)
        if s.contains(hit.id) {
            s.remove(hit.id)
            if g.kind.isLookAlike && s.isEmpty { return }  // "Delete Others" always leaves at least one photo
        } else {
            s.insert(hit.id)
        }
        kept[g.id] = s
    }

    /// Single-photo groups: mark every photo to go, or none.
    func markAll(_ g: CleanupGroup, delete: Bool) {
        kept[g.id] = delete ? [] : Set(g.photos.map(\.id))
    }

    func toDelete(_ g: CleanupGroup) -> [SearchHit] { g.photos.filter { !isKept($0, in: g) } }

    // MARK: - Deleting

    /// Moves the marked photos to Recently Deleted (iOS asks first). Returns the localIDs deleted; empty if the user
    /// cancelled the system confirmation.
    func delete(_ g: CleanupGroup) async throws -> Set<String> {
        let victims = toDelete(g)
        guard !victims.isEmpty else { return [] }
        deleting = g.id
        defer { deleting = nil }
        do {
            _ = try await LibraryActions.delete(assetIDs: victims.map(\.localID))
        } catch let error where AppModel.userCancelled(error) {
            return []
        }
        let gone = Set(victims.map(\.id))
        await services.loadedCleanup?.forget(victims.map(\.localID))
        groups = groups.compactMap { g -> CleanupGroup? in
            var g = g
            g.photos.removeAll { gone.contains($0.id) }
            if g.kind.isLookAlike ? g.photos.count < 2 : g.photos.isEmpty { return nil }
            if let k = g.keep, gone.contains(k) { g.keep = g.photos.first?.id }
            return g
        }
        kept = kept.mapValues { $0.subtracting(gone) }
        return Set(victims.map(\.localID))
    }
}
