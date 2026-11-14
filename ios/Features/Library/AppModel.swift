import Observation
import Photos
import SwiftUI

/// What the grid shows: the whole library (lazy PHFetchResult) or ranked search results.
struct GridItems {
    var fetch: PHFetchResult<PHAsset>?
    var assets: [PHAsset] = []
    var version = 0  // bumps whenever the source changes, so the grid resets scroll and identity

    var count: Int { fetch?.count ?? assets.count }
    subscript(i: Int) -> PHAsset { fetch?.object(at: i) ?? assets[i] }
}

enum ActiveQuery: Equatable {
    case text(String)
    case image(UIImage, refine: String)
    case similar(localID: String)
    case samePlace(localID: String)
}

/// Screens pushed onto the navigation stack.
enum Route: Hashable {
    case photo(String)   // PHAsset localIdentifier
    case cleanUp
}

@MainActor @Observable
final class AppModel {
    var access: PHAuthorizationStatus = PhotoLibrary.shared.status
    var items = GridItems()
    private(set) var hits: [SearchHit] = []   // the ranked results shown (empty while browsing)
    var query: ActiveQuery?
    var queryTags: [String] = []
    var status: LocalizedStringResource?
    var isSearching = false
    var searchFailures = 0          // drives the error haptic
    var progress = IndexProgress()
    var modelError: String?
    var picked: String?             // localID of the photo whose match card is open
    var searchText = ""
    var path: [Route] = []
    var errorMessage: String?

    /// Multi-select in the grid (Select in the toolbar, or long-press → Select).
    var isSelecting = false
    var selection: Set<String> = []

    /// Optional features: shown only when their resources are bundled.
    private(set) var placeAvailable = false
    private(set) var keywordsAvailable = false

    let assistant = Assistant()
    let cleanUp: CleanUpModel
    let services = AppServices.shared

    private var searchTask: Task<Void, Never>?
    private var searchGeneration = 0
    private var observer: LibraryObserver?
    private var progressTask: Task<Void, Never>?
    private var explainText: String?        // the semantic part of the last text query

    init() { cleanUp = CleanUpModel(services: AppServices.shared) }

    var isLimited: Bool { access == .limited }
    var hasAccess: Bool { access == .authorized || access == .limited }

    // MARK: - Lifecycle

    func start() async {
        access = PhotoLibrary.shared.status
        guard hasAccess else { return }
        if observer == nil {  // first time with access; later changes arrive through the observer
            observer = LibraryObserver { [weak self] in Task { @MainActor in self?.libraryChanged() } }
            reloadBrowse()
        }
        await startIndexing()
    }

    func requestAccess() async {
        access = await PhotoLibrary.shared.requestAccess()
        await start()
    }

    private func startIndexing() async {
        do {
            let indexer = try await services.indexer()
            modelError = nil
            if progressTask == nil {
                progressTask = Task { [weak self] in
                    for await p in await indexer.updates() {
                        guard let self else { return }
                        let finished = p.state == .finished && self.progress.state != .finished
                        self.progress = p
                        if finished { self.cleanUp.indexingFinished() }  // measure new photos for Clean Up
                    }
                }
            }
            await indexer.start()
            placeAvailable = await services.placeIndex() != nil
            keywordsAvailable = await services.tagger() != nil
        } catch {
            modelError = String(describing: error)
        }
    }

    func setIndexingPaused(_ paused: Bool) async {
        await (try? services.indexer())?.setPaused(paused)
    }

    private func libraryChanged() {
        access = PhotoLibrary.shared.status
        if query == nil { reloadBrowse() }
        Task { await (try? services.indexer())?.start() }
    }

    private func reloadBrowse() {
        items = GridItems(fetch: PhotoLibrary.shared.fetchImages(), version: items.version + 1)
        hits = []
    }

    // MARK: - The search field

    /// One field for everything (docs/mac-app.md "One search field"): a description searches, a question is answered,
    /// a command ("make an album of these") is planned and previewed.
    func submit() {
        let text = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        if case .image(let image, _) = query {
            start(.image(image, refine: text))
            return
        }
        guard !text.isEmpty else { return }
        switch Router.route(text) {
        case .search: search(text)
        case .question: ask(text)
        case .command: runCommand(text)
        }
    }

    /// A plain search (also what keyword chips run).
    func search(_ text: String) {
        assistant.reset()
        start(.text(text))
    }

    func search(image: UIImage) {
        assistant.reset()
        start(.image(image, refine: searchText.trimmingCharacters(in: .whitespaces)))
    }

    func moreLikeThis(_ localID: String) {
        picked = nil
        searchText = ""
        assistant.reset()
        start(.similar(localID: localID))
    }

    /// Photos of the same room or place, through our trained head (search.py `_same_place`).
    func samePlace(_ localID: String) {
        picked = nil
        searchText = ""
        assistant.reset()
        start(.samePlace(localID: localID))
    }

    func clear() {
        searchTask?.cancel()
        searchGeneration += 1
        assistant.reset()
        query = nil; queryTags = []; status = nil; searchText = ""; picked = nil; isSearching = false
        reloadBrowse()
    }

    private func start(_ q: ActiveQuery) {
        searchTask?.cancel()
        searchTask = Task { [weak self] in _ = await self?.perform(q) }
    }

    /// Runs `q`, shows its results in the grid and returns them; nil when it failed or a newer search replaced it.
    @discardableResult
    func perform(_ q: ActiveQuery, limit: Int = 120) async -> [SearchHit]? {
        searchGeneration += 1
        let generation = searchGeneration
        query = q
        picked = nil
        isSearching = true
        status = "Searching…"
        do {
            _ = try await services.encoder()
            let response = try await response(for: q, limit: limit)
            try Task.checkCancellation()
            guard generation == searchGeneration else { return nil }
            queryTags = response.queryTags
            hits = response.hits
            items = GridItems(assets: PhotoLibrary.shared.assets(response.hits.map(\.localID)), version: items.version + 1)
            let ms = Int(response.elapsed.components.seconds * 1000 + response.elapsed.components.attoseconds / 1_000_000_000_000_000)
            status = response.hits.isEmpty ? "No matches" : "\(response.hits.count) best matches · \(ms) ms · on this device"
            isSearching = false
            return response.hits
        } catch is CancellationError {
            return nil
        } catch {
            guard generation == searchGeneration else { return nil }
            if case SearchEngine.Failure.notIndexed = error {
                status = "That photo isn’t indexed yet"
            } else {
                status = "Search isn’t available yet"
            }
            searchFailures += 1
            isSearching = false
            return nil
        }
    }

    private func response(for q: ActiveQuery, limit: Int) async throws -> SearchResponse {
        var request = SearchRequest()
        request.limit = limit
        switch q {
        case .text(let raw):
            let places = (try? await services.store.placeNames()) ?? []
            let parsed = QueryParser.parse(raw, places: places)
            request.text = parsed.text.nilIfEmpty
            explainText = request.text
            request.filters = SearchFilters(after: parsed.after, before: parsed.before, place: parsed.place)
        case .image(let image, let refine):
            guard let cg = PhotoLibrary.cgImage(from: image) else { throw SearchEngine.Failure.modelsUnavailable }
            let encoder = try await services.encoder()
            request.imageVector = try await Task.detached(priority: .userInitiated) { try encoder.embed(images: [cg])[0] }.value
            request.text = refine.nilIfEmpty
        case .similar(let localID):
            request.similarTo = try await services.store.id(forLocalID: localID)
            if request.similarTo == nil { throw SearchEngine.Failure.notIndexed }
        case .samePlace(let localID):
            let clock = ContinuousClock(), start = clock.now
            guard let place = await services.placeIndex() else { throw SearchEngine.Failure.modelsUnavailable }
            guard let id = try await services.store.id(forLocalID: localID) else { throw SearchEngine.Failure.notIndexed }
            let hits = try await place.samePlace(as: id, limit: limit)
            return SearchResponse(hits: hits, elapsed: clock.now - start)
        }
        return try await services.engine.search(request)
    }

    // MARK: - Selection

    func startSelecting(_ localID: String? = nil) {
        picked = nil
        isSelecting = true
        if let localID { selection.insert(localID) }
    }

    func endSelecting() {
        isSelecting = false
        selection = []
    }

    func toggleSelection(_ localID: String) {
        if selection.contains(localID) { selection.remove(localID) } else { selection.insert(localID) }
    }

    /// "these" in a command: the selection, else the photo whose card is open, else the results shown (never the
    /// whole library).
    func commandPhotos() -> [String] {
        if !selection.isEmpty { return hitsOrder(selection) }
        if let picked { return [picked] }
        return query == nil ? [] : hits.map(\.localID)
    }

    private func hitsOrder(_ ids: Set<String>) -> [String] {
        let ranked = hits.map(\.localID).filter { ids.contains($0) }
        return ranked + ids.subtracting(ranked).sorted()
    }

    /// Takes deleted photos out of the results and the selection right away (browsing reloads through PhotoKit).
    func dropFromGrid(_ localIDs: Set<String>) {
        selection.subtract(localIDs)
        if picked.map(localIDs.contains) == true { picked = nil }
        guard query != nil else { return }
        hits.removeAll { localIDs.contains($0.localID) }
        items = GridItems(assets: items.assets.filter { !localIDs.contains($0.localIdentifier) }, version: items.version + 1)
    }

    // MARK: - Match card

    /// Why `localID` matched the current query (the web prototype's match card).
    func explain(_ localID: String) async -> Explanation? {
        guard let id = try? await services.store.id(forLocalID: localID) else { return nil }
        let context: MatchContext
        switch query {
        case .text: context = explainText.map { .text($0) } ?? .browse
        case .image: context = .photo(tags: queryTags)
        case .similar(let ref), .samePlace(let ref):
            context = (try? await services.store.id(forLocalID: ref)).map { .similar($0) } ?? .browse
        case nil: context = .browse
        }
        return try? await services.engine.explain(id, context: context)
    }

    /// The photo's keywords (the vocabulary the Mac app writes into Photos); tapping one searches for it.
    func keywords(for localID: String) async -> [String] {
        guard let tagger = await services.tagger(), let id = try? await services.store.id(forLocalID: localID),
              let v = await services.engine.vector(for: id) else { return [] }
        return tagger.keywords(v)
    }
}

/// Bridges PHPhotoLibraryChangeObserver (new photos, deletions, limited-selection changes) to a closure.
final class LibraryObserver: NSObject, PHPhotoLibraryChangeObserver, @unchecked Sendable {
    private let onChange: @Sendable () -> Void
    init(_ onChange: @escaping @Sendable () -> Void) {
        self.onChange = onChange
        super.init()
        PHPhotoLibrary.shared().register(self)
    }
    deinit { PHPhotoLibrary.shared().unregisterChangeObserver(self) }
    func photoLibraryDidChange(_ changeInstance: PHChange) { onChange() }
}
