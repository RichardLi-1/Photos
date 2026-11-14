import Foundation
import Observation
import Photos

/// Questions and commands from the search field (docs/mac-app.md "Ask and commands", "Changing photos"; the iOS twin
/// of the Mac's Assistant.swift). A command is planned (`PlannerFactory`), its photos are found, and anything that
/// changes the library becomes a preview card that runs only on Confirm, and then through PhotoKit, where iOS asks
/// once more. Lives on `AppModel.assistant`.
@MainActor @Observable
final class Assistant {
    var card: AssistantCard?
    let planner: any Planner = PlannerFactory.make()
    @ObservationIgnored var task: Task<Void, Never>?

    func reset() {
        task?.cancel()
        task = nil
        card = nil
    }
}

/// The card above the search field.
struct AssistantCard: Identifiable {
    let id = UUID()
    var content: Content

    enum Content {
        /// The photos that match the question, plus an answer from the on-device model when there is one.
        case ask(question: String, searched: String, answer: String?, evidence: [String], answering: Bool)
        case working(String)
        case message(String)
        case cleanUp(AgentPlan.CleanupKind?)
        case preview(CommandPreview)                     // waits for Confirm
        case running(CommandPreview)
        case done(String)
        case failed(String)
    }
}

/// What a confirmed command will change.
struct CommandPreview {
    enum Change { case newAlbum(String), addToAlbum(LibraryActions.Album), delete }
    let change: Change
    let photos: [String]   // PHAsset localIdentifiers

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
        switch change {
        case .newAlbum, .addToAlbum: String(localized: "Albums are made in Photos. Your photos aren’t moved or changed.")
        case .delete: String(localized: "They move to Recently Deleted in Photos, where you can recover them for 30 days. iOS asks you to confirm once more.")
        }
    }

    var isDelete: Bool {
        if case .delete = change { return true }
        return false
    }
}

extension AppModel {
    // MARK: - Ask

    /// Searches for what the question is about, then (with Apple Intelligence) answers from those photos' dates,
    /// places, text and concepts, on the device. Without a model the card says so and shows the matches.
    func ask(_ question: String) {
        let query = Router.searchText(forQuestion: question)
        let answering = Answerer.isAvailable
        assistant.reset()
        assistant.card = AssistantCard(content: .ask(question: question, searched: query, answer: nil, evidence: [], answering: answering))
        let id = assistant.card?.id
        assistant.task = Task {
            guard let hits = await perform(.text(query)), !Task.isCancelled else { return }
            let top = Array(hits.prefix(8))
            var answer: String?
            if answering && !top.isEmpty {
                answer = await Answerer.answer(question, evidence: await evidence(for: top))
            }
            guard !Task.isCancelled, assistant.card?.id == id else { return }
            assistant.card?.content = .ask(question: question, searched: query, answer: answer, evidence: top.map(\.localID),
                                           answering: false)
        }
    }

    /// Photo 1…n as the model sees them: what the index already knows, no pixels.
    private func evidence(for hits: [SearchHit]) async -> [AnswerEvidence] {
        let records = Dictionary(((try? await services.store.records(hits.map(\.id))) ?? []).map { ($0.id, $0) },
                                 uniquingKeysWith: { a, _ in a })
        var out: [AnswerEvidence] = []
        for (i, hit) in hits.enumerated() {
            let r = records[hit.id]
            var concepts: [String] = []
            if let v = await services.engine.vector(for: hit.id) { concepts = await services.engine.tags(for: v, k: 6) }
            out.append(AnswerEvidence(number: i + 1, date: r?.taken, place: r?.place, text: r?.ocr, concepts: concepts))
        }
        return out
    }

    // MARK: - Commands

    func runCommand(_ text: String) {
        assistant.reset()
        let context = PlannerContext(selectionCount: selection.count, albumNames: LibraryActions.albums().map(\.name))
        let planner = assistant.planner
        assistant.card = AssistantCard(content: .working(String(localized: "Working on “\(text)”…")))
        assistant.task = Task {
            let plan = await planner.plan(text, context: context)
            guard !Task.isCancelled else { return }
            await execute(plan)
        }
    }

    func confirmCommand() {
        guard let card = assistant.card, case .preview(let preview) = card.content else { return }
        assistant.card?.content = .running(preview)
        assistant.task = Task {
            let content: AssistantCard.Content
            do {
                content = .done(try await apply(preview))
            } catch let error where Self.userCancelled(error) {
                content = .done(String(localized: "Cancelled. Nothing was changed."))  // the user said no in iOS's own confirmation
            } catch {
                content = .failed(error.localizedDescription)
            }
            guard !Task.isCancelled, assistant.card?.id == card.id else { return }
            assistant.card?.content = content
        }
    }

    func cancelCommand() { assistant.reset() }

    /// Opens Clean Up on the closest matching group.
    func openCleanUp(_ kind: AgentPlan.CleanupKind?) {
        cleanUp.filter = CleanupFilter(kind)
        assistant.reset()
        path.append(.cleanUp)
    }

    /// Runs a confirmed change through LibraryActions (PhotoKit) and says what happened.
    private func apply(_ preview: CommandPreview) async throws -> String {
        switch preview.change {
        case .newAlbum(let name):
            let (album, added) = try await LibraryActions.saveAlbum(named: name, assetIDs: preview.photos)
            return added == 1 ? String(localized: "Added 1 photo to “\(album.name)” in Photos.")
                : String(localized: "Added \(added) photos to “\(album.name)” in Photos.")
        case .addToAlbum(let album):
            let added = try await LibraryActions.add(preview.photos, toAlbum: album.id)
            return added == 0 ? String(localized: "They were already in “\(album.name)”.")
                : added == 1 ? String(localized: "Added 1 photo to “\(album.name)”.")
                : String(localized: "Added \(added) photos to “\(album.name)”.")
        case .delete:
            let n = try await LibraryActions.delete(assetIDs: preview.photos)
            dropFromGrid(Set(preview.photos))  // the library observer reindexes, which drops them from the index
            return n == 1 ? String(localized: "Moved 1 photo to Recently Deleted.") : String(localized: "Moved \(n) photos to Recently Deleted.")
        }
    }

    // MARK: - Executor

    private func execute(_ plan: AgentPlan) async {
        func say(_ content: AssistantCard.Content) { assistant.card = AssistantCard(content: content) }

        if let reply = plan.reply { return say(.message(reply)) }
        var photos: [String] = []
        for step in plan.steps {
            switch step {
            case .findPhotos(.selection):
                photos = commandPhotos()
                guard !photos.isEmpty else {
                    return say(.message(String(localized: "Which photos? Tap Select to choose some, or search first, then try again.")))
                }
            case .findPhotos(.search(let query, let limit)):
                guard let hits = await perform(.text(query), limit: limit) else {
                    if !Task.isCancelled { say(.failed(String(localized: "Search isn’t available yet."))) }
                    return
                }
                guard !Task.isCancelled else { return }
                photos = hits.map(\.localID)  // the grid now shows exactly the photos the command will use
                guard !photos.isEmpty else { return say(.message(String(localized: "Nothing matched “\(query)”."))) }
            case .listAlbums:
                say(.message(albumsSummary()))
            case .saveAlbum(let name):
                let exists = LibraryActions.albums().first { $0.name == name }
                return preview(exists.map { CommandPreview.Change.addToAlbum($0) } ?? .newAlbum(name), photos, say)
            case .addToAlbum(let name):
                let album = LibraryActions.findAlbum(name, in: LibraryActions.albums())
                let fresh = name.trimmingCharacters(in: .whitespacesAndNewlines.union(.init(charactersIn: "\"'“”")))
                return preview(album.map { CommandPreview.Change.addToAlbum($0) } ?? .newAlbum(fresh.prefix(1).uppercased() + fresh.dropFirst()),
                               photos, say)
            case .delete:
                return preview(.delete, photos, say)
            case .openCleanUp(let kind):
                return say(.cleanUp(kind))
            }
        }
        // A plan that only found photos ("find dogs"): the grid shows them, nothing to confirm.
        if case .working = assistant.card?.content { assistant.card = nil }
    }

    /// A preview card, or why there's nothing to confirm (no access, too many).
    private func preview(_ change: CommandPreview.Change, _ photos: [String], _ say: (AssistantCard.Content) -> Void) {
        let isDelete = CommandPreview(change: change, photos: []).isDelete
        let status = LibraryActions.status
        guard status == .authorized || (isDelete && status == .limited) else {
            return say(.message(String(localized: "Albums need full access to your photos. Allow it in Settings → Apps → Photo Search → Photos.")))
        }
        let cap = isDelete ? LibraryActions.maxDelete : LibraryActions.maxAlbumBatch
        guard photos.count <= cap else {
            return say(.message(String(localized: "That’s \(photos.count) photos; at most \(cap) at a time. Select fewer and try again.")))
        }
        say(.preview(CommandPreview(change: change, photos: photos)))
    }

    private func albumsSummary() -> String {
        guard LibraryActions.status == .authorized else {
            return String(localized: "Photo Search can see your albums only with full access to your photos.")
        }
        let albums = LibraryActions.albums()
        guard !albums.isEmpty else { return String(localized: "You don’t have any albums yet. Try “make an album of my beach photos”.") }
        let list = albums.prefix(12).map { "\($0.name) (\($0.count))" }.joined(separator: ", ")
        return albums.count == 1 ? String(localized: "You have 1 album: \(list).") : String(localized: "You have \(albums.count) albums: \(list).")
    }

    nonisolated static func userCancelled(_ error: Error) -> Bool {
        let e = error as NSError
        return (e.domain == PHPhotosErrorDomain && e.code == PHPhotosError.Code.userCancelled.rawValue)
            || (e.domain == NSCocoaErrorDomain && e.code == NSUserCancelledError)
    }

    // MARK: - Selection actions (direct: the user picked the photos and the action)

    func addSelection(toAlbum album: LibraryActions.Album) {
        let ids = commandPhotos()
        runAction {
            let added = try await LibraryActions.add(ids, toAlbum: album.id)
            return added == 0 ? String(localized: "They were already in “\(album.name)”.")
                : added == 1 ? String(localized: "Added 1 photo to “\(album.name)”.")
                : String(localized: "Added \(added) photos to “\(album.name)”.")
        }
    }

    func saveSelection(asAlbum name: String) {
        let ids = commandPhotos()
        runAction {
            let (album, added) = try await LibraryActions.saveAlbum(named: name, assetIDs: ids)
            return added == 1 ? String(localized: "Added 1 photo to “\(album.name)” in Photos.")
                : String(localized: "Added \(added) photos to “\(album.name)” in Photos.")
        }
    }

    /// Moves `localIDs` to Recently Deleted; iOS shows its own confirmation first.
    func delete(_ localIDs: [String]) {
        assistant.reset()
        assistant.task = Task { await deletePhotos(localIDs) }
    }

    /// The same, awaitable: true when photos were deleted (false if the user cancelled iOS's confirmation or it failed).
    @discardableResult
    func deletePhotos(_ localIDs: [String]) async -> Bool {
        do {
            let n = try await LibraryActions.delete(assetIDs: localIDs)
            dropFromGrid(Set(localIDs))  // the library observer reindexes, which drops them from the index
            endSelecting()
            assistant.card = AssistantCard(content: .done(n == 1 ? String(localized: "Moved 1 photo to Recently Deleted.")
                                                          : String(localized: "Moved \(n) photos to Recently Deleted.")))
            return n > 0
        } catch let error where Self.userCancelled(error) {
            return false
        } catch {
            assistant.card = AssistantCard(content: .failed(error.localizedDescription))
            return false
        }
    }

    private func runAction(_ action: @escaping @MainActor () async throws -> String) {
        assistant.reset()
        assistant.task = Task {
            do {
                let message = try await action()
                endSelecting()
                assistant.card = AssistantCard(content: .done(message))
            } catch let error where Self.userCancelled(error) {
                return
            } catch {
                assistant.card = AssistantCard(content: .failed(error.localizedDescription))
            }
        }
    }
}
