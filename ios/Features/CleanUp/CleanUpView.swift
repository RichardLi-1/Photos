import Photos
import SwiftUI

/// Clean Up: groups of photos you may not need, each with its reason and a Delete button. Pull to refresh.
struct CleanUpView: View {
    let model: AppModel

    var body: some View {
        @Bindable var cleanUp = model.cleanUp
        let groups = cleanUp.visibleGroups
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 14) {
                CleanUpHeader(cleanUp: cleanUp)
                if groups.isEmpty {
                    CleanUpEmptyState(cleanUp: cleanUp).frame(maxWidth: .infinity).padding(.top, 24)
                }
                ForEach(groups) { g in
                    CleanupGroupCard(model: model, group: g)
                }
            }
            .padding(16)
            .frame(maxWidth: 900)
            .frame(maxWidth: .infinity)
        }
        .refreshable { await cleanUp.reload() }
        .navigationTitle("Clean Up")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Menu {
                    Picker("Show", selection: $cleanUp.filter) {
                        ForEach(CleanupFilter.allCases) { Text($0.title).tag($0) }
                    }
                } label: {
                    Label("Show: \(cleanUp.filter.title)", systemImage: cleanUp.filter == .all
                          ? "line.3.horizontal.decrease.circle" : "line.3.horizontal.decrease.circle.fill")
                }
            }
        }
        .onAppear { cleanUp.appear() }
        .onDisappear { cleanUp.visible = false }
    }
}

private struct CleanUpHeader: View {
    let cleanUp: CleanUpModel

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Nothing is deleted until you tap Delete. Deleted photos go to Recently Deleted in Photos for 30 days.")
                .font(.callout).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let line = statusText(cleanUp.status) {
                Text(line).font(.footnote).foregroundStyle(.secondary)
                if cleanUp.status.isBusy, cleanUp.status.total > 0 {
                    ProgressView(value: Double(cleanUp.status.measured), total: Double(cleanUp.status.total))
                        .accessibilityHidden(true)
                }
            }
        }
        .accessibilityElement(children: .combine)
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

private struct CleanUpEmptyState: View {
    let cleanUp: CleanUpModel

    var body: some View {
        if let failure = cleanUp.failure {
            ContentUnavailableView("Couldn’t Look for Photos to Clean Up", systemImage: "exclamationmark.triangle",
                                   description: Text(failure))
        } else if cleanUp.loading || !cleanUp.loaded {
            ProgressView("Looking for duplicates, blurry photos and screenshots…")
                .padding(.vertical, 40)
        } else {
            ContentUnavailableView("Nothing to Clean Up", systemImage: "sparkles",
                                   description: cleanUp.status.isBusy ? Text("Still checking photos; more may show up when that’s done.") : nil)
        }
    }
}

/// One group: what it is and why, its photos (tap to keep or remove), and Delete.
private struct CleanupGroupCard: View {
    let model: AppModel
    let group: CleanupGroup
    @Environment(\.dynamicTypeSize) private var typeSize

    private var columns: [GridItem] {
        [GridItem(.adaptive(minimum: typeSize.isAccessibilitySize ? 150 : 96, maximum: 180), spacing: 8, alignment: .top)]
    }

    var body: some View {
        let cleanUp = model.cleanUp
        let victims = cleanUp.toDelete(group)
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Label(title, systemImage: group.kind.symbol).font(.headline)
                Text("\(group.photos.count)").font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                Spacer()
                if !group.kind.isLookAlike {
                    Menu {
                        Button("Select All to Delete") { cleanUp.markAll(group, delete: true) }
                        Button("Keep All") { cleanUp.markAll(group, delete: false) }
                    } label: {
                        Image(systemName: "ellipsis.circle").frame(minWidth: 44, minHeight: 44)
                    }
                    .accessibilityLabel("Select")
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
                Text(hint(victims.count)).font(.caption).foregroundStyle(.secondary)
                Spacer()
                if cleanUp.deleting == group.id { ProgressView().controlSize(.small) }
                Button(role: .destructive) { delete() } label: {
                    Text(group.kind.isLookAlike ? String(localized: "Delete Others") : String(localized: "Delete Selected"))
                        .frame(minHeight: 32)
                }
                .buttonStyle(.bordered)
                .tint(.red)
                .disabled(victims.isEmpty || cleanUp.deleting != nil)
                .accessibilityHint("Moves the marked photos to Recently Deleted. iOS asks you to confirm first.")
            }
        }
        .padding(14)
        .glassBackground(in: RoundedRectangle(cornerRadius: 22, style: .continuous), interactive: false)
    }

    private var title: String {
        group.kind == .nearDuplicate && group.burst ? String(localized: "Burst") : group.kind.title
    }

    private func hint(_ n: Int) -> String {
        if n == 0 {
            return group.kind.isLookAlike ? String(localized: "Nothing marked to delete.")
                : String(localized: "Tap the photos you want to delete.")
        }
        return n == 1 ? String(localized: "1 photo marked to delete.") : String(localized: "\(n) photos marked to delete.")
    }

    private func delete() {
        let cleanUp = model.cleanUp
        Task {
            do {
                let gone = try await cleanUp.delete(group)
                if !gone.isEmpty { model.dropFromGrid(gone) }  // the library observer reindexes
            } catch {
                model.errorMessage = String(localized: "Couldn’t delete: \(error.localizedDescription)")
            }
        }
    }
}

/// A photo in a group: dimmed with a trash badge when marked to go, a check on the one kept.
private struct CleanupTile: View {
    let model: AppModel
    let group: CleanupGroup
    let hit: SearchHit

    var body: some View {
        let cleanUp = model.cleanUp
        let kept = cleanUp.isKept(hit, in: group)
        let reason = group.reasons[hit.id]
        Button { cleanUp.toggle(hit, in: group) } label: {
            VStack(alignment: .leading, spacing: 4) {
                Color(.secondarySystemBackground)
                    .aspectRatio(1, contentMode: .fit)
                    .overlay {
                        if let asset = PhotoLibrary.shared.assets([hit.localID]).first { Thumbnail(asset: asset) }
                    }
                    .overlay { if !kept { Color.black.opacity(0.4) } }
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay {
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(kept ? Color.accentColor : Color.red, lineWidth: !kept || group.kind.isLookAlike ? 2.5 : 0)
                    }
                    .overlay(alignment: .topTrailing) { badge(kept: kept).padding(5) }
                Text(caption(kept: kept, reason: reason))
                    .font(.caption2).foregroundStyle(.secondary).lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .contextMenu {
            Button { model.path.append(.photo(hit.localID)) } label: { Label("Open", systemImage: "arrow.up.left.and.arrow.down.right") }
        }
        .accessibilityLabel(caption(kept: kept, reason: reason))
        .accessibilityAddTraits(.isImage)
        .accessibilityHint(kept ? "Marks this photo to delete" : "Keeps this photo")
    }

    @ViewBuilder
    private func badge(kept: Bool) -> some View {
        if !kept {
            Image(systemName: "trash.circle.fill").symbolRenderingMode(.palette).foregroundStyle(.white, .red)
                .font(.title3).accessibilityHidden(true)
        } else if group.kind.isLookAlike {
            Image(systemName: "checkmark.circle.fill").symbolRenderingMode(.palette).foregroundStyle(.white, Color.accentColor)
                .font(.title3).accessibilityHidden(true)
        }
    }

    private func caption(kept: Bool, reason: String?) -> String {
        if group.kind.isLookAlike {
            if !kept { return String(localized: "Delete") }
            return group.keep == hit.id ? String(localized: "Keep · best") : String(localized: "Keep")
        }
        let first = reason?.split(separator: "\n").first.map(String.init) ?? ""
        return kept ? first : String(localized: "Delete · \(first)")
    }
}
