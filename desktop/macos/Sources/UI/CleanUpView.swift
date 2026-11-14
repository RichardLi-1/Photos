import Photos
import SwiftUI

/// Which groups the Clean Up section shows.
enum CleanupFilter: String, CaseIterable, Identifiable {
    case all, duplicates, blurry, screenshots, documents, accidental
    var id: String { rawValue }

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
        case .screenshot: "macwindow"
        case .document: "doc.text"
        case .accidental: "hand.raised"
        }
    }
}

/// State of the Clean Up section (docs/mac-app.md "Clean up"): the groups, which photos the user keeps, and the
/// background stats pass. Nothing is deleted until the user clicks Delete, and then only through PhotoKit
/// (system confirmation, Recently Deleted for 30 days). Folder photos are read-only: they are shown, never deleted.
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
    private let services: DesktopServices

    init(services: DesktopServices) { self.services = services }

    var visibleGroups: [CleanupGroup] { groups.filter { filter.includes($0.kind) } }

    static func isLibrary(_ hit: SearchHit) -> Bool { hit.localID.hasPrefix(PhotoRef.assetPrefix) }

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

    /// The section opened: compute the groups if anything changed since last time.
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

    /// Folder photos are always kept (read-only).
    func isKept(_ hit: SearchHit, in g: CleanupGroup) -> Bool { !Self.isLibrary(hit) || keptSet(g).contains(hit.id) }

    func toggle(_ hit: SearchHit, in g: CleanupGroup) {
        guard Self.isLibrary(hit) else { return }
        var s = keptSet(g)
        if s.contains(hit.id) {
            s.remove(hit.id)
            // Look-alikes: "Delete Others" always leaves at least one photo.
            if g.kind.isLookAlike && !g.photos.contains(where: { !Self.isLibrary($0) || s.contains($0.id) }) { return }
        } else {
            s.insert(hit.id)
        }
        kept[g.id] = s
    }

    /// Single-photo groups: mark every photo to go, or none.
    func markAll(_ g: CleanupGroup, delete: Bool) {
        kept[g.id] = delete ? [] : Set(g.photos.map(\.id))
    }

    /// Photos-library photos marked to go.
    func toDelete(_ g: CleanupGroup) -> [SearchHit] { g.photos.filter { !isKept($0, in: g) } }

    // MARK: - Deleting

    /// Moves the marked photos to Recently Deleted (macOS asks first). Returns the index ids deleted; empty if the
    /// user cancelled the system confirmation.
    func delete(_ g: CleanupGroup) async throws -> Set<Int64> {
        let victims = toDelete(g)
        let assetIDs = LibraryActions.assetIDs(victims.map(\.localID))
        guard !assetIDs.isEmpty else { return [] }
        deleting = g.id
        defer { deleting = nil }
        do {
            _ = try await LibraryActions.delete(assetIDs: assetIDs)
        } catch {
            let ns = error as NSError
            if ns.domain == PHPhotosErrorDomain && ns.code == PHPhotosError.Code.userCancelled.rawValue { return [] }
            throw error
        }
        let gone = Set(victims.map(\.id))
        await (try? services.cleanup())?.forget(victims.map(\.localID))
        groups = groups.compactMap { g -> CleanupGroup? in
            var g = g
            g.photos.removeAll { gone.contains($0.id) }
            if (g.kind.isLookAlike ? g.photos.count < 2 : g.photos.isEmpty) { return nil }
            if let k = g.keep, gone.contains(k) { g.keep = g.photos.first?.id }
            return g
        }
        kept = kept.mapValues { $0.subtracting(gone) }
        return gone
    }
}

// MARK: - Views

/// The Clean Up section: groups of photos you may not need, each with its reason and a Delete button.
struct CleanUpView: View {
    let model: AppModel

    var body: some View {
        let cleanUp = model.cleanUp
        let groups = cleanUp.visibleGroups
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 14) {
                CleanUpHeader(model: model)
                if groups.isEmpty {
                    CleanUpEmptyState(model: model).frame(maxWidth: .infinity).padding(.top, 40)
                }
                ForEach(groups) { g in
                    CleanupGroupCard(model: model, group: g)
                }
            }
            .padding(14)
        }
        .navigationTitle(String(localized: "Clean Up"))
        .onAppear { cleanUp.appear() }
        .onDisappear { cleanUp.visible = false }
    }
}

struct CleanUpHeader: View {
    let model: AppModel

    var body: some View {
        @Bindable var cleanUp = model.cleanUp
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Text("Photos you may not need").font(.title3.weight(.semibold))
                Spacer()
                if cleanUp.loading { ProgressView().controlSize(.small) }
                Button { Task { await cleanUp.reload() } } label: { Label("Refresh", systemImage: "arrow.clockwise") }
                    .disabled(cleanUp.loading)
                    .help("Look for duplicates, blurry photos and screenshots again")
            }
            Text("Nothing is deleted until you click Delete. Deleted photos go to Recently Deleted in Photos for 30 days. Photos from folders are read-only: they appear here, but stay where they are.")
                .font(.callout).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let line = statusText(cleanUp.status) {
                HStack(spacing: 8) {
                    Text(line).font(.caption).foregroundStyle(.secondary)
                    if cleanUp.status.isBusy, cleanUp.status.total > 0 {
                        ProgressView(value: Double(cleanUp.status.measured), total: Double(cleanUp.status.total))
                            .controlSize(.small).frame(maxWidth: 160)
                    }
                }
            }
            Picker("Show", selection: $cleanUp.filter) {
                ForEach(CleanupFilter.allCases) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
        }
        .padding(14)
        .glassBackground(in: RoundedRectangle(cornerRadius: 14), prominent: true)
    }

    private func statusText(_ s: Cleanup.Status) -> String? {
        let done = s.measured.formatted(), total = s.total.formatted()
        switch s.state {
        case .idle: return nil
        case .running: return String(localized: "Checking sharpness and duplicates: \(done) of \(total) photos. Groups fill in as photos are checked.")
        case .paused(let why): return String(localized: "\(why) · \(done) of \(total) photos checked")
        case .finished: return String(localized: "All \(total) photos checked")
        }
    }
}

struct CleanUpEmptyState: View {
    let model: AppModel

    var body: some View {
        let cleanUp = model.cleanUp
        VStack(spacing: 10) {
            if let failure = cleanUp.failure {
                Image(systemName: "exclamationmark.triangle").font(.system(size: 36)).foregroundStyle(.secondary)
                Text("Couldn’t look for photos to clean up").font(.title3)
                Text(failure).foregroundStyle(.secondary).multilineTextAlignment(.center)
            } else if cleanUp.loading || !cleanUp.loaded {
                ProgressView()
                Text("Looking for duplicates, blurry photos and screenshots…").foregroundStyle(.secondary)
            } else {
                Image(systemName: "sparkles").font(.system(size: 36)).foregroundStyle(.secondary)
                Text("Nothing to clean up").font(.title3)
                if cleanUp.status.isBusy {
                    Text("Still checking photos; more may show up when that’s done.").foregroundStyle(.secondary)
                }
            }
        }
        .padding(30)
    }
}

/// One group: what it is and why, its photos (click to keep or remove), and Delete.
struct CleanupGroupCard: View {
    let model: AppModel
    let group: CleanupGroup
    private let columns = [GridItem(.adaptive(minimum: 110, maximum: 160), spacing: 8, alignment: .top)]

    var body: some View {
        let cleanUp = model.cleanUp
        let victims = cleanUp.toDelete(group)
        let folderCount = group.photos.filter { !CleanUpModel.isLibrary($0) }.count
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Label(title, systemImage: group.kind.symbol).font(.headline)
                Text("\(group.photos.count)").font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                Spacer()
                if !group.kind.isLookAlike {
                    Button("Select All") { cleanUp.markAll(group, delete: true) }.buttonStyle(.link)
                    Button("Select None") { cleanUp.markAll(group, delete: false) }.buttonStyle(.link)
                }
            }
            ForEach(group.summary, id: \.self) { line in
                Text(line).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            LazyVGrid(columns: columns, alignment: .leading, spacing: 8) {
                ForEach(group.photos) { hit in
                    CleanupTile(model: model, group: group, hit: hit)
                }
            }
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(hint(victims.count)).font(.caption).foregroundStyle(.secondary)
                    if folderCount > 0 {
                        Label(folderCount == 1 ? String(localized: "1 photo is in a folder: read-only, it stays where it is.")
                              : String(localized: "\(folderCount) photos are in folders: read-only, they stay where they are."),
                              systemImage: "lock")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                Spacer()
                if cleanUp.deleting == group.id { ProgressView().controlSize(.small) }
                Button(role: .destructive) { delete() } label: {
                    Text(group.kind.isLookAlike ? String(localized: "Delete Others") : String(localized: "Delete Selected"))
                }
                .disabled(victims.isEmpty || cleanUp.deleting != nil)
                .help("Move the marked photos to Recently Deleted in Photos. macOS asks you to confirm first.")
            }
        }
        .padding(14)
        .glassBackground(in: RoundedRectangle(cornerRadius: 14))
    }

    private var title: String {
        group.kind == .nearDuplicate && group.burst ? String(localized: "Burst") : group.kind.title
    }

    private func hint(_ n: Int) -> String {
        if n == 0 {
            return group.kind.isLookAlike ? String(localized: "Nothing marked to delete.")
                : String(localized: "Click the photos you want to delete.")
        }
        return n == 1 ? String(localized: "1 photo marked to delete. Click a photo to keep or remove it.")
            : String(localized: "\(n) photos marked to delete. Click a photo to keep or remove it.")
    }

    private func delete() {
        let cleanUp = model.cleanUp
        Task {
            do {
                let gone = try await cleanUp.delete(group)
                guard !gone.isEmpty else { return }
                model.removeHits(gone)
                await model.reindex()  // the index forgets them on this scan
            } catch {
                model.errorMessage = String(localized: "Couldn’t delete: \(error.localizedDescription)")
            }
        }
    }
}

/// A photo in a group: dimmed with a trash badge when marked to go, a check on the one kept, a lock on folder photos.
struct CleanupTile: View {
    let model: AppModel
    let group: CleanupGroup
    let hit: SearchHit

    var body: some View {
        let cleanUp = model.cleanUp
        let library = CleanUpModel.isLibrary(hit)
        let kept = cleanUp.isKept(hit, in: group)
        let reason = group.reasons[hit.id]
        VStack(alignment: .leading, spacing: 4) {
            Color.clear
                .aspectRatio(1, contentMode: .fit)
                .overlay { Thumbnail(localID: hit.localID) }
                .overlay { if !kept { Color.black.opacity(0.4) } }
                .clipShape(RoundedRectangle(cornerRadius: 6))
                .overlay {
                    RoundedRectangle(cornerRadius: 6)
                        .strokeBorder(kept ? Color.accentColor : Color.red, lineWidth: !kept || (group.kind.isLookAlike && library) ? 2.5 : 0)
                }
                .overlay(alignment: .topTrailing) { badge(library: library, kept: kept).padding(5) }
            Text(caption(library: library, kept: kept, reason: reason))
                .font(.caption2).foregroundStyle(.secondary).lineLimit(2)
        }
        .contentShape(Rectangle())
        .onTapGesture(count: 2) { model.open(hit) }
        .onTapGesture { cleanUp.toggle(hit, in: group) }
        .help(reason ?? (library ? String(localized: "Click to keep or delete this photo") : String(localized: "In a folder: read-only")))
        .contextMenu {
            Button("Open") { model.open(hit) }
            if library { Button("Show in Photos") { model.showInPhotos(hit) } }
            else { Button("Show in Finder") { model.revealInFinder(hit) } }
        }
        .accessibilityElement()
        .accessibilityLabel(caption(library: library, kept: kept, reason: reason))
        .accessibilityAddTraits(.isImage)
        .accessibilityAction(named: kept ? String(localized: "Mark to delete") : String(localized: "Keep")) { cleanUp.toggle(hit, in: group) }
    }

    @ViewBuilder
    private func badge(library: Bool, kept: Bool) -> some View {
        if !library {
            Image(systemName: "lock.circle.fill").symbolRenderingMode(.palette).foregroundStyle(.white, .gray)
                .font(.title3)
        } else if !kept {
            Image(systemName: "trash.circle.fill").symbolRenderingMode(.palette).foregroundStyle(.white, .red)
                .font(.title3)
        } else if group.kind.isLookAlike {
            Image(systemName: "checkmark.circle.fill").symbolRenderingMode(.palette).foregroundStyle(.white, Color.accentColor)
                .font(.title3)
        }
    }

    private func caption(library: Bool, kept: Bool, reason: String?) -> String {
        if !library { return String(localized: "Folder · read-only") }
        if group.kind.isLookAlike {
            if !kept { return String(localized: "Delete") }
            return group.keep == hit.id ? String(localized: "Keep · best") : String(localized: "Keep")
        }
        let first = reason?.split(separator: "\n").first.map(String.init) ?? ""
        return kept ? first : String(localized: "Delete · \(first)")
    }
}
