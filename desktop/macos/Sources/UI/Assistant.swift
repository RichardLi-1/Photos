import Foundation
import Observation
import Photos

/// Ask and commands from the search field (docs/mac-app.md "Ask and commands", "Changing photos"). A command is planned
/// (`Planner`), its photos are found, and anything that changes the library becomes a preview card that runs only on
/// Confirm, like the web Executor's dry run plus confirm token. Lives on `AppModel.assistant`.
@MainActor @Observable
final class Assistant {
    var card: AssistantCard?
    /// Set by the Clean Up section to open itself on a group; while nil, the card only points to it.
    var openCleanUp: ((AgentPlan.CleanupKind?) -> Void)?
    let planner: any Planner = Assistant.makePlanner()
    @ObservationIgnored var task: Task<Void, Never>?

    /// RulePlanner, plus Apple's on-device model where the SDK and the Mac have it (ios/Core/Agent/OnDeviceModel.swift).
    private static func makePlanner() -> any Planner { PlannerFactory.make() }

    func reset() {
        task?.cancel()
        task = nil
        card = nil
    }

    /// An existing album for a loosely typed name: exact, then prefix, then substring, ignoring case.
    nonisolated static func findAlbum(_ name: String, in albums: [LibraryActions.Album]) -> LibraryActions.Album? {
        LibraryActions.findAlbum(name, in: albums)
    }
}

/// The card at the top of the results. It belongs to one grid: it shows only while the grid shows `mode`.
struct AssistantCard: Identifiable {
    let id = UUID()
    let mode: GridMode
    var content: Content

    enum Content {
        case ask(question: String, searched: String)     // no model to answer: the matching photos as evidence
        case working(String)
        case message(String)
        case cleanUp(AgentPlan.CleanupKind?)
        case preview(CommandPreview)                     // waits for Confirm
        case running(CommandPreview)
        case done(String)
        case failed(String)
    }
}

/// What a confirmed command will change. Only Photos-library photos; folder photos are counted in `skipped`.
struct CommandPreview {
    enum Change { case newAlbum(String), addToAlbum(LibraryActions.Album), delete }
    let change: Change
    let photos: [SearchHit]
    let skipped: Int

    var title: String {
        let n = photos.count
        switch change {
        case .newAlbum(let name):
            return n == 1 ? String(localized: "Add 1 photo to new album “\(name)”") : String(localized: "Add \(n) photos to new album “\(name)”")
        case .addToAlbum(let album):
            return n == 1 ? String(localized: "Add 1 photo to “\(album.name)”") : String(localized: "Add \(n) photos to “\(album.name)”")
        case .delete:
            return n == 1 ? String(localized: "Delete 1 photo") : String(localized: "Delete \(n) photos")
        }
    }

    var detail: String {
        var s: String
        switch change {
        case .newAlbum, .addToAlbum: s = String(localized: "Albums are made in Photos. Your photos aren’t moved or changed.")
        case .delete: s = String(localized: "They move to Recently Deleted in Photos, where you can recover them for 30 days. macOS asks you to confirm once more.")
        }
        if skipped > 0 {
            s += " " + (skipped == 1 ? String(localized: "1 folder photo is left out: folder photos are read-only.")
                        : String(localized: "\(skipped) folder photos are left out: folder photos are read-only."))
        }
        return s
    }

    var isDelete: Bool {
        if case .delete = change { return true }
        return false
    }
}

extension AppModel {
    // MARK: - Ask

    /// No on-device model to answer with yet: search for what the question is about and say so on the card.
    func ask(_ question: String) {
        let query = Router.searchText(forQuestion: question)
        search(query)
        assistant.card = AssistantCard(mode: .text(query), content: .ask(question: question, searched: query))
    }

    // MARK: - Commands

    func runCommand(_ text: String) {
        let startMode = mode
        let context = PlannerContext(selectionCount: selectedIDs.count, albumNames: LibraryActions.albums().map(\.name))
        let planner = assistant.planner
        assistant.card = AssistantCard(mode: startMode, content: .working(String(localized: "Working on “\(text)”…")))
        assistant.task = Task {
            let plan = await planner.plan(text, context: context)
            guard !Task.isCancelled else { return }
            await execute(plan, from: startMode)
        }
    }

    func confirmCommand() {
        guard let card = assistant.card, case .preview(let preview) = card.content else { return }
        assistant.card?.content = .running(preview)
        let ids = LibraryActions.assetIDs(preview.photos.map(\.localID))
        assistant.task = Task {
            let content: AssistantCard.Content
            do {
                content = .done(try await perform(preview, ids: ids, cardMode: card.mode))
            } catch let error where Self.userCancelled(error) {
                content = .done(String(localized: "Cancelled. Nothing was changed."))  // the user said no in macOS's own confirmation
            } catch {
                content = .failed(error.localizedDescription)
            }
            guard !Task.isCancelled, assistant.card?.id == card.id else { return }
            assistant.card?.content = content
        }
    }

    /// Runs a confirmed preview through LibraryActions (PhotoKit) and says what happened.
    private func perform(_ preview: CommandPreview, ids: [String], cardMode: GridMode) async throws -> String {
        defer { library.albums = LibraryActions.albums() }
        switch preview.change {
        case .newAlbum(let name):
            let (album, added) = try await LibraryActions.saveAlbum(named: name, assetIDs: ids)
            return added == 1 ? String(localized: "Added 1 photo to “\(album.name)” in Photos.")
                : String(localized: "Added \(added) photos to “\(album.name)” in Photos.")
        case .addToAlbum(let album):
            let added = try await LibraryActions.add(ids, toAlbum: album.id)
            return added == 0 ? String(localized: "They were already in “\(album.name)”.")
                : added == 1 ? String(localized: "Added 1 photo to “\(album.name)”.")
                : String(localized: "Added \(added) photos to “\(album.name)”.")
        case .delete:
            let n = try await LibraryActions.delete(assetIDs: ids)
            dropFromGrid(Set(preview.photos.map(\.id)), mode: cardMode)
            Task { await reindex() }  // the rescan drops them from the index
            return n == 1 ? String(localized: "Moved 1 photo to Recently Deleted.") : String(localized: "Moved \(n) photos to Recently Deleted.")
        }
    }

    func cancelCommand() { assistant.reset() }

    // MARK: - Executor

    private func execute(_ plan: AgentPlan, from startMode: GridMode) async {
        var shown = startMode
        func say(_ content: AssistantCard.Content) { assistant.card = AssistantCard(mode: shown, content: content) }

        if let reply = plan.reply { return say(.message(reply)) }
        var photos: [SearchHit] = []
        for step in plan.steps {
            switch step {
            case .findPhotos(.selection):
                photos = commandSelection()
                guard !photos.isEmpty else {
                    return say(.message(String(localized: "Which photos? Select some in the grid (⌘-click for several), or search first, then try again.")))
                }
            case .findPhotos(.search(let query, let limit)):
                let response: SearchResponse
                do { response = try await Self.commandSearch(query, limit: limit, services: services) } catch {
                    return say(.failed(String(localized: "Search failed: \(error.localizedDescription)")))
                }
                guard !Task.isCancelled, mode == startMode else { return }
                shown = .text(query)
                run(shown) { (response, nil) }   // the grid shows exactly the photos the command will use
                photos = response.hits
                guard !photos.isEmpty else { return say(.message(String(localized: "Nothing matched “\(query)”."))) }
            case .listAlbums:
                say(.message(albumsSummary()))
            case .saveAlbum(let name):
                let exists = LibraryActions.albums().first { $0.name == name }
                return preview(exists.map { CommandPreview.Change.addToAlbum($0) } ?? .newAlbum(name), photos, say)
            case .addToAlbum(let name):
                let album = Assistant.findAlbum(name, in: LibraryActions.albums())
                let fresh = name.trimmingCharacters(in: .whitespacesAndNewlines.union(.init(charactersIn: "\"'“”")))
                return preview(album.map { CommandPreview.Change.addToAlbum($0) } ?? .newAlbum(fresh.prefix(1).uppercased() + fresh.dropFirst()), photos, say)
            case .delete:
                return preview(.delete, photos, say)
            case .openCleanUp(let kind):
                return say(.cleanUp(kind))
            }
        }
        // A plan that only found photos ("find dogs"): the grid shows them, nothing to confirm.
        if case .working = assistant.card?.content { assistant.card = nil }
    }

    /// A preview card, or why there's nothing to confirm (folder photos only, no access, too many).
    private func preview(_ change: CommandPreview.Change, _ photos: [SearchHit], _ say: (AssistantCard.Content) -> Void) {
        let library = photos.filter { !LibraryActions.assetIDs([$0.localID]).isEmpty }
        guard !library.isEmpty else {
            return say(.message(String(localized: "These are all folder photos, which Photo Search only reads. Albums and deleting work on photos in your Photos library.")))
        }
        guard PhotosLibrarySource.status == .authorized else {
            return say(.message(String(localized: "Photo Search needs full access to Photos for this. Allow it in System Settings → Privacy & Security → Photos.")))
        }
        let cap = CommandPreview(change: change, photos: [], skipped: 0).isDelete ? LibraryActions.maxDelete : LibraryActions.maxAlbumBatch
        guard library.count <= cap else {
            return say(.message(String(localized: "That’s \(library.count) photos; at most \(cap) at a time. Select fewer and try again.")))
        }
        say(.preview(CommandPreview(change: change, photos: library, skipped: photos.count - library.count)))
    }

    /// "these": the grid selection, else the photo in the inspector, else the results shown (not all photos).
    private func commandSelection() -> [SearchHit] {
        if !selectedIDs.isEmpty { return hits.filter { selectedIDs.contains($0.id) } }
        if let h = hit(selection) { return [h] }
        return mode == .browse ? [] : hits
    }

    private func albumsSummary() -> String {
        guard PhotosLibrarySource.isAuthorized else {
            return String(localized: "Photo Search can’t see your Photos albums. Turn on the Photos library first.")
        }
        let albums = LibraryActions.albums()
        guard !albums.isEmpty else { return String(localized: "You don’t have any albums yet. Try “make an album of my beach photos”.") }
        let list = albums.prefix(12).map { "\($0.name) (\($0.count))" }.joined(separator: ", ")
        return albums.count == 1 ? String(localized: "You have 1 album: \(list).") : String(localized: "You have \(albums.count) albums: \(list).")
    }

    /// Takes deleted photos out of the grid right away (if it still shows the command's results).
    private func dropFromGrid(_ ids: Set<Int64>, mode cardMode: GridMode) {
        selectedIDs.subtract(ids)
        guard mode == cardMode else { return }
        let remaining = SearchResponse(hits: hits.filter { !ids.contains($0.id) }, elapsed: elapsed ?? .zero), understood = understood
        run(mode) { (remaining, understood) }
    }

    /// The same search as the search field (QueryParser reads dates and places), with the command's limit.
    nonisolated private static func commandSearch(_ q: String, limit: Int, services: DesktopServices) async throws -> SearchResponse {
        let places = (try? await services.store.placeNames()) ?? []
        let parsed = QueryParser.parse(q, places: places)
        var req = SearchRequest(text: parsed.text.isEmpty ? nil : parsed.text)
        req.filters = SearchFilters(after: parsed.after, before: parsed.before, place: parsed.place)
        req.limit = limit
        return try await services.engine.search(req)
    }

    nonisolated private static func userCancelled(_ error: Error) -> Bool {
        let e = error as NSError
        return (e.domain == PHPhotosErrorDomain && e.code == PHPhotosError.Code.userCancelled.rawValue)
            || (e.domain == NSCocoaErrorDomain && e.code == NSUserCancelledError)
    }
}
