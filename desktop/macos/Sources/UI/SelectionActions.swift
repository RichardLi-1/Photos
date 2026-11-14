import AppKit
import Photos
import SwiftUI

/// The grid's photo actions (docs/mac-app.md "Changing photos"): multi-select, Add to Album, Save as Album, Delete.
/// Only Photos-library photos can be changed, all through `LibraryActions` (PhotoKit); folder photos are read-only.

/// The album list and the prompts the actions open. Lives on `AppModel.library`.
struct LibraryActionState {
    var albums: [LibraryActions.Album] = []
    var newAlbum: AlbumRequest?     // "New Album…" / "Save as Album" waiting for a name
    var delete: DeleteRequest?      // waiting for our own confirmation (macOS then asks once more)
    var notice: String?             // a short confirmation shown at the bottom of the grid

    struct AlbumRequest: Identifiable { let id = UUID(); let assetIDs: [String]; let suggestedName: String }
    struct DeleteRequest: Identifiable { let id = UUID(); let hits: [SearchHit]; let skipped: Int }  // skipped: folder photos
}

extension AppModel {
    // MARK: - Selection

    /// Photos-library photos can be changed; folder photos can't.
    nonisolated static func isLibraryPhoto(_ hit: SearchHit) -> Bool { !LibraryActions.assetIDs([hit.localID]).isEmpty }

    /// The selected photos, in grid order.
    var selectedHits: [SearchHit] { hits.filter { selectedIDs.contains($0.id) } }

    /// What an action on `hit` applies to: the whole selection if `hit` is part of it, else just `hit` (like Finder).
    func targets(for hit: SearchHit) -> [SearchHit] { selectedIDs.contains(hit.id) ? selectedHits : [hit] }

    /// A click in the grid. Plain selects one (clicking the only selected photo again deselects it), ⌘ toggles, shift adds
    /// the range from the last clicked photo in grid order. `selection` (the inspector's photo) is the last clicked one.
    func click(_ hit: SearchHit, modifiers: NSEvent.ModifierFlags) {
        if selectedIDs.isEmpty, let s = selection { selectedIDs = [s] }
        if modifiers.contains(.shift), let anchor = selection, let a = hits.firstIndex(where: { $0.id == anchor }),
           let b = hits.firstIndex(where: { $0.id == hit.id }) {
            selectedIDs.formUnion(hits[min(a, b)...max(a, b)].map(\.id))
        } else if modifiers.contains(.command) {
            if selectedIDs.remove(hit.id) == nil {
                selectedIDs.insert(hit.id)
                selection = hit.id
            } else if selection == hit.id {
                selection = selectedHits.last?.id
            }
        } else if selectedIDs == [hit.id] && selection == hit.id {
            clearSelection()
        } else {
            selectedIDs = [hit.id]
            selection = hit.id
        }
    }

    func clearSelection() {
        selectedIDs = []
        selection = nil
    }

    // MARK: - Albums

    func refreshAlbums() { library.albums = LibraryActions.albums() }

    func addToAlbum(_ hits: [SearchHit], _ album: LibraryActions.Album) {
        let ids = LibraryActions.assetIDs(hits.map(\.localID))
        guard !ids.isEmpty else { return }
        Task {
            do {
                let added = try await LibraryActions.add(ids, toAlbum: album.id)
                notify(added == 0 ? String(localized: "Already in “\(album.name)”")
                       : added == 1 ? String(localized: "Added 1 photo to “\(album.name)”")
                       : String(localized: "Added \(added) photos to “\(album.name)”"))
                refreshAlbums()
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    /// "New Album…": asks for a name, then creates the album with these photos (folder photos are left out).
    func promptNewAlbum(_ hits: [SearchHit], suggestedName: String = "") {
        let ids = LibraryActions.assetIDs(hits.map(\.localID))
        guard !ids.isEmpty else { return }
        library.newAlbum = .init(assetIDs: ids, suggestedName: suggestedName)
    }

    /// Save as Album: every Photos-library photo in the current results.
    var canSaveResults: Bool { mode != .browse && hits.contains(where: Self.isLibraryPhoto) }

    func promptSaveResults() {
        let name: String
        switch mode {
        case .text(let q): name = q
        case .photo(let file): name = String(localized: "Like \(file)")
        case .similar: name = String(localized: "More Like This")
        case .samePlace: name = String(localized: "Same Place")
        case .browse, .cleanUp: name = ""
        }
        promptNewAlbum(hits, suggestedName: name)
    }

    func createAlbum(named name: String, assetIDs: [String]) {
        Task {
            do {
                let (album, added) = try await LibraryActions.saveAlbum(named: name, assetIDs: assetIDs)
                notify(added == 1 ? String(localized: "Added 1 photo to “\(album.name)”")
                       : String(localized: "Added \(added) photos to “\(album.name)”"))
                refreshAlbums()
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    // MARK: - Delete

    /// Opens our own confirmation first; `confirmDelete` then hands over to PhotoKit, which asks again.
    func requestDelete(_ hits: [SearchHit]) {
        let photos = hits.filter(Self.isLibraryPhoto)
        guard !photos.isEmpty else { return }
        library.delete = .init(hits: photos, skipped: hits.count - photos.count)
    }

    /// Moves the photos to Recently Deleted (30 days) and drops them from the grid right away; the rescan this starts
    /// drops them from the index.
    func confirmDelete(_ request: LibraryActionState.DeleteRequest) {
        library.delete = nil
        let ids = LibraryActions.assetIDs(request.hits.map(\.localID))
        Task {
            do {
                let n = try await LibraryActions.delete(assetIDs: ids)
                removeHits(Set(request.hits.map(\.id)))
                notify(n == 1 ? String(localized: "Moved 1 photo to Recently Deleted")
                       : String(localized: "Moved \(n) photos to Recently Deleted"))
                await reindex()
            } catch let error where Self.isCancel(error) {
                // The user said no in macOS's own confirmation.
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    nonisolated private static func isCancel(_ error: Error) -> Bool {
        let e = error as NSError
        return (e.domain == PHPhotosErrorDomain && e.code == PHPhotosError.Code.userCancelled.rawValue)
            || (e.domain == NSCocoaErrorDomain && e.code == NSUserCancelledError)
    }

    private func notify(_ message: String) { library.notice = message }
}

/// The context menu of a grid photo. With several photos selected and this one among them, it acts on all of them.
struct PhotoActionsMenu: View {
    let model: AppModel
    let hit: SearchHit

    var body: some View {
        let targets = model.targets(for: hit)
        let photos = targets.filter(AppModel.isLibraryPhoto)  // folder photos are read-only
        if targets.count == 1 {
            Button("More Like This") { model.moreLikeThis(hit.id) }
            if model.placeAvailable { Button("Same Place") { model.samePlace(hit.id) } }
            Divider()
            Button("Open") { model.open(hit) }
            if PhotoRef(localID: hit.localID)?.fileURL != nil { Button("Show in Finder") { model.revealInFinder(hit) } }
            if !photos.isEmpty { Button("Show in Photos") { model.showInPhotos(hit) } }
        }
        if !photos.isEmpty {
            Divider()
            Menu(photos.count == 1 ? String(localized: "Add to Album") : String(localized: "Add \(photos.count) Photos to Album")) {
                ForEach(model.library.albums) { album in
                    Button(album.name) { model.addToAlbum(photos, album) }
                }
                if !model.library.albums.isEmpty { Divider() }
                Button("New Album…") { model.promptNewAlbum(photos) }
            }
            Divider()
            Button(photos.count == 1 ? String(localized: "Delete…") : String(localized: "Delete \(photos.count) Photos…"), role: .destructive) {
                model.requestDelete(targets)
            }
        }
    }
}

/// The album-name prompt, the delete confirmation, the transient confirmation line, and Esc to deselect.
struct LibraryActionDialogs: ViewModifier {
    @Bindable var model: AppModel
    @State private var albumName = ""

    func body(content: Content) -> some View {
        content
            .alert("New Album", isPresented: Binding(get: { model.library.newAlbum != nil }, set: { if !$0 { model.library.newAlbum = nil } }),
                   presenting: model.library.newAlbum) { request in
                TextField("Album name", text: $albumName)
                Button("Create") { model.createAlbum(named: albumName, assetIDs: request.assetIDs) }
                Button("Cancel", role: .cancel) {}
            } message: { request in
                Text(request.assetIDs.count == 1 ? String(localized: "1 photo from your Photos library")
                     : String(localized: "\(request.assetIDs.count) photos from your Photos library"))
            }
            .onChange(of: model.library.newAlbum?.id) { albumName = model.library.newAlbum?.suggestedName ?? "" }
            .confirmationDialog(deleteTitle, isPresented: Binding(get: { model.library.delete != nil }, set: { if !$0 { model.library.delete = nil } }),
                                titleVisibility: .visible, presenting: model.library.delete) { request in
                Button(request.hits.count == 1 ? String(localized: "Delete") : String(localized: "Delete \(request.hits.count) Photos"),
                       role: .destructive) { model.confirmDelete(request) }
                Button("Cancel", role: .cancel) {}
            } message: { request in
                Text(deleteMessage(request))
            }
            .overlay(alignment: .bottom) {
                if let notice = model.library.notice {
                    Label(notice, systemImage: "checkmark.circle.fill")
                        .font(.callout)
                        .padding(.horizontal, 14).padding(.vertical, 8)
                        .glassBackground(in: Capsule(), prominent: true)
                        .padding(.bottom, 16)
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                        .task(id: notice) {
                            guard (try? await Task.sleep(for: .seconds(3))) != nil else { return }
                            model.library.notice = nil
                        }
                }
            }
            .animation(.default, value: model.library.notice)
            .background {
                // Esc clears the selection. Only while something is selected, so Esc still clears the search field otherwise.
                if !model.selectedIDs.isEmpty {
                    Button("Deselect All") { model.clearSelection() }
                        .keyboardShortcut(.cancelAction)
                        .opacity(0).frame(width: 0, height: 0)
                        .accessibilityHidden(true)
                }
            }
            .task(id: model.includePhotos) { model.refreshAlbums() }
            .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in model.refreshAlbums() }
    }

    private var deleteTitle: String {
        guard let n = model.library.delete?.hits.count else { return "" }
        return n == 1 ? String(localized: "Delete this photo from your Photos library?")
            : String(localized: "Delete \(n) photos from your Photos library?")
    }

    private func deleteMessage(_ request: LibraryActionState.DeleteRequest) -> String {
        var s = String(localized: "They move to Recently Deleted in Photos, where you can recover them for 30 days. macOS asks you to confirm once more.")
        if request.skipped > 0 {
            s += " " + String(localized: "\(request.skipped) photos from folders are skipped; Photo Search never changes folder photos.")
        }
        return s
    }
}

extension View {
    func libraryActionDialogs(_ model: AppModel) -> some View { modifier(LibraryActionDialogs(model: model)) }
}
