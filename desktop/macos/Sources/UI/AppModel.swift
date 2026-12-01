import AppKit
import Foundation
import Observation
import UniformTypeIdentifiers

/// What the grid is showing.
enum GridMode: Equatable {
    case browse
    case text(String)
    case similar(Int64)
    case samePlace(Int64)
    case photo(String)  // a dropped image file name
    case cleanUp        // the Clean Up section (CleanUpView.swift), not a grid
}

/// A folder the user granted access to, remembered across launches as a security-scoped bookmark (read-only).
struct FolderSource: Identifiable, Hashable {
    var id: String { url.path }
    let url: URL
    var available: Bool
}

@MainActor @Observable
final class AppModel {
    let services: DesktopServices
    private(set) var folders: [FolderSource] = []
    private(set) var includePhotos = UserDefaults.standard.bool(forKey: Keys.photos)
    private(set) var status = IndexStatus()
    private(set) var modelsReady = false
    private(set) var modelError: String?
    private(set) var placeAvailable = false
    private(set) var keywordsAvailable = false
    private(set) var keywordsEnabled = UserDefaults.standard.bool(forKey: Keys.keywords)
    private(set) var keywordStatus = PhotosKeywords.Status()

    var queryText = ""
    private(set) var mode: GridMode = .browse
    private(set) var hits: [SearchHit] = []
    private(set) var queryTags: [String] = []
    private(set) var understood: String?
    private(set) var elapsed: Duration?
    private(set) var searching = false
    var selection: Int64?
    var selectedIDs: Set<Int64> = []     // grid multi-select (⌘-click, shift-click); `selection` is the inspector's photo
    var library = LibraryActionState()   // albums and the album/delete prompts (SelectionActions.swift)
    let assistant = Assistant()          // Ask and commands from the search field (Assistant.swift)
    let cleanUp: CleanUpModel            // duplicates, blurry photos, screenshots (CleanUpView.swift)
    var errorMessage: String?
    var photosSetupPresented = false     // the Photos setup sheet (PhotosSetup.swift)

    private var accessed: [URL] = []
    private var searchTask: Task<Void, Never>?
    private var lastBrowseRefresh = ContinuousClock.now

    private enum Keys {
        static let bookmarks = "folderBookmarks", photos = "includePhotosLibrary", keywords = "writePhotosKeywords"
        static let setupSeen = "photosSetupSeen"
    }

    init(services: DesktopServices = .shared) {
        self.services = services
        cleanUp = CleanUpModel(services: services)
        restoreFolders()
        // First launch with nothing to search yet: walk through the Photos setup before macOS asks for anything.
        photosSetupPresented = !hasSeenPhotosSetup && folders.isEmpty && !includePhotos
        // "find duplicates", "clean up blurry photos"… open Clean Up on the matching filter.
        assistant.openCleanUp = { [weak self] kind in
            guard let self else { return }
            showCleanUp()
            cleanUp.filter = switch kind {
            case .exactDuplicate?, .nearDuplicate?: .duplicates
            case .blurry?: .blurry
            case .screenshot?, .meme?: .screenshots
            case .receipt?, .document?, .whiteboard?: .documents
            case .accidental?, .dark?, .overexposed?: .accidental
            case nil: .all
            }
        }
    }

    // MARK: - Startup

    func start() async {
        do {
            _ = try await services.encoder()
            modelsReady = true
        } catch {
            modelError = String(localized: "The on-device models could not be loaded: \(error.localizedDescription)")
            return
        }
        placeAvailable = await services.placeIndex() != nil
        await refreshBrowse()
        if let keywords = await services.photosKeywords() {
            keywordsAvailable = true
            Task { [weak self] in
                for await s in await keywords.updates() { self?.keywordStatus = s }
            }
        }
        guard let indexer = try? await services.indexer() else { return }
        Task { [weak self] in
            for await s in await indexer.updates() {
                guard let self else { return }
                let finished = s.state == .finished && self.status.state != .finished
                self.status = s
                if case .browse = self.mode, finished || ContinuousClock.now - self.lastBrowseRefresh > .seconds(2) {
                    await self.refreshBrowse()
                }
                if finished { await self.tagPhotosIfEnabled(); self.cleanUp.indexingFinished() }
            }
        }
        await reindex()
    }

    private var sources: IndexSources {
        IndexSources(folders: folders.filter(\.available).map(\.url), photosLibrary: includePhotos && PhotosLibrarySource.isAuthorized,
                     unavailable: folders.filter { !$0.available }.map(\.url))
    }

    func reindex() async {
        guard modelsReady, let indexer = try? await services.indexer() else { return }
        await indexer.start(sources)
    }

    func setPaused(_ paused: Bool) async {
        await (try? services.indexer())?.setPaused(paused)
    }

    // MARK: - Sources

    func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = true
        panel.prompt = String(localized: "Add")
        panel.message = String(localized: "Choose folders of photos to search. Photo Search only reads them; nothing is moved, changed or uploaded.")
        guard panel.runModal() == .OK else { return }
        addFolders(panel.urls)
    }

    func addFolders(_ urls: [URL]) {
        for url in urls {
            guard !folders.contains(where: { $0.url.standardizedFileURL == url.standardizedFileURL }) else { continue }
            _ = url.startAccessingSecurityScopedResource()
            accessed.append(url)
            folders.append(FolderSource(url: url, available: true))
        }
        saveBookmarks()
        Task { await reindex() }
    }

    func removeFolder(_ folder: FolderSource) {
        folders.removeAll { $0.id == folder.id }
        if let i = accessed.firstIndex(of: folder.url) { accessed.remove(at: i).stopAccessingSecurityScopedResource() }
        saveBookmarks()
        Task {
            await reindex()
            await refreshBrowse()
        }
    }

    func setIncludePhotos(_ on: Bool) async {
        if on {
            if !(await enablePhotosLibrary()) {
                errorMessage = String(localized: "Photo Search doesn’t have access to Photos. You can allow it in System Settings → Privacy & Security → Photos.")
            }
            return
        }
        includePhotos = false
        UserDefaults.standard.set(false, forKey: Keys.photos)
        await reindex()
    }

    /// Turns on Photos library indexing, asking macOS for access first if needed. False if access was refused.
    @discardableResult
    func enablePhotosLibrary() async -> Bool {
        if !PhotosLibrarySource.isAuthorized {
            let s = await PhotosLibrarySource.requestAccess()
            guard s == .authorized || s == .limited else { return false }
        }
        guard !includePhotos else { return true }
        includePhotos = true
        UserDefaults.standard.set(true, forKey: Keys.photos)
        await reindex()
        return true
    }

    // MARK: - Photos setup (PhotosSetup.swift)

    var hasSeenPhotosSetup: Bool { UserDefaults.standard.bool(forKey: Keys.setupSeen) }

    func openPhotosSetup() { photosSetupPresented = true }

    /// However the sheet closes, it doesn't open by itself again.
    func photosSetupDismissed() { UserDefaults.standard.set(true, forKey: Keys.setupSeen) }

    private func restoreFolders() {
        var anyStale = false
        for data in UserDefaults.standard.array(forKey: Keys.bookmarks) as? [Data] ?? [] {
            var stale = false
            guard let url = try? URL(resolvingBookmarkData: data, options: [.withSecurityScope, .withoutUI], relativeTo: nil,
                                     bookmarkDataIsStale: &stale) else { continue }
            let ok = url.startAccessingSecurityScopedResource() && FileManager.default.fileExists(atPath: url.path)
            if ok { accessed.append(url) }
            anyStale = anyStale || (stale && ok)
            folders.append(FolderSource(url: url, available: ok))
        }
        if anyStale { saveBookmarks() }  // the folder moved or was renamed: refresh its bookmark
    }

    private func saveBookmarks() {
        let datas = folders.compactMap { try? $0.url.bookmarkData(options: [.withSecurityScope, .securityScopeAllowOnlyReadAccess],
                                                                    includingResourceValuesForKeys: nil, relativeTo: nil) }
        UserDefaults.standard.set(datas, forKey: Keys.bookmarks)
    }

    // MARK: - Photos keywords (docs/photos-integration.md)

    /// Settings → Photos → "Add keywords to Photos". Turning it off stops writing; it doesn't remove what was written.
    func setKeywordsEnabled(_ on: Bool) async {
        keywordsEnabled = on
        UserDefaults.standard.set(on, forKey: Keys.keywords)
        if on { await tagPhotosIfEnabled() } else { await services.photosKeywords()?.stop() }
    }

    func removeAllKeywords() async {
        keywordsEnabled = false
        UserDefaults.standard.set(false, forKey: Keys.keywords)
        await services.photosKeywords()?.removeAll()
    }

    private func tagPhotosIfEnabled() async {
        guard keywordsEnabled, includePhotos, PhotosLibrarySource.isAuthorized else { return }
        await services.photosKeywords()?.start()
    }

    /// The keywords this photo gets (the match card's chips), whether or not they are written to Photos.
    func keywords(for id: Int64) async -> [String] {
        guard let tagger = await services.tagger(), let v = await services.engine.vector(for: id) else { return [] }
        return tagger.keywords(v)
    }

    func showInPhotos(_ hit: SearchHit) {
        guard case .asset(let id)? = PhotoRef(localID: hit.localID) else { return }
        Task.detached(priority: .userInitiated) {
            do {
                if !PhotosScripting.isRunning { try await PhotosScripting.launchHidden() }
                // The first time, macOS asks the user here; afterwards this only reads the answer.
                let permission = PhotosScripting.permission(ask: true)
                if PhotosPermissions.interpret(permission) == .denied { throw PhotosScripting.Failure(code: Int(permission)) }
                try PhotosScripting.reveal(id)
            } catch {
                await MainActor.run { self.errorMessage = error.localizedDescription }
            }
        }
    }

    // MARK: - Search

    /// The search field's Return: a search, a question (Ask) or a command, by `Router`'s rules.
    func submitSearch() {
        let q = queryText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return showAll() }
        assistant.reset()
        switch Router.route(q) {
        case .search: search(q)
        case .question: ask(q)
        case .command: runCommand(q)
        }
    }

    /// A plain text search; QueryParser reads dates and places out of it.
    func search(_ q: String) {
        run(.text(q)) { [services] in
            let places = (try? await services.store.placeNames()) ?? []
            let parsed = QueryParser.parse(q, places: places)
            var req = SearchRequest(text: parsed.text.isEmpty ? nil : parsed.text)
            req.filters = SearchFilters(after: parsed.after, before: parsed.before, place: parsed.place)
            let res = try await services.engine.search(req)
            return (res, Self.describe(parsed))
        }
    }

    func moreLikeThis(_ id: Int64) {
        run(.similar(id)) { [services] in
            var req = SearchRequest()
            req.similarTo = id
            return (try await services.engine.search(req), nil)
        }
    }

    func samePlace(_ id: Int64) {
        run(.samePlace(id)) { [services] in
            guard let place = await services.placeIndex() else { throw SearchEngine.Failure.modelsUnavailable }
            let clock = ContinuousClock(), t = clock.now
            let hits = try await place.samePlace(as: id)
            return (SearchResponse(hits: hits, elapsed: clock.now - t), nil)
        }
    }

    /// Search by a photo dropped onto the window (it doesn't have to be in the library; nothing is stored).
    func searchByImage(_ url: URL) {
        run(.photo(url.lastPathComponent)) { [services] in
            let encoder = try await services.encoder()
            guard let image = FolderScanner.cgImage(url, maxSide: DesktopIndexer.maxSide) else { throw SigLIPEncoder.Failure.badOutput }
            var req = SearchRequest()
            req.imageVector = try encoder.embed(images: [image]).first
            return (try await services.engine.search(req), nil)
        }
    }

    /// Shows the Clean Up section instead of the grid.
    func showCleanUp() {
        searchTask?.cancel()
        mode = .cleanUp
        hits = []
        understood = nil; elapsed = nil; queryTags = []; searching = false
        selection = nil; selectedIDs = []
        assistant.reset()
    }

    func showAll() {
        searchTask?.cancel()
        mode = .browse
        understood = nil; elapsed = nil; queryTags = []
        selection = nil; selectedIDs = []
        assistant.reset()
        Task { await refreshBrowse() }
    }

    func run(_ newMode: GridMode, _ work: @escaping @Sendable () async throws -> (SearchResponse, String?)) {
        searchTask?.cancel()
        mode = newMode
        selection = nil; selectedIDs = []
        searching = true
        searchTask = Task {
            do {
                let (res, understood) = try await work()
                guard !Task.isCancelled else { return }
                hits = res.hits
                queryTags = res.queryTags
                elapsed = res.elapsed
                self.understood = understood
            } catch {
                guard !Task.isCancelled else { return }
                hits = []
                errorMessage = String(localized: "Search failed: \(error.localizedDescription)")
            }
            searching = false
        }
    }

    private func refreshBrowse() async {
        lastBrowseRefresh = .now
        guard case .browse = mode else { return }
        hits = (try? await services.reader.browse()) ?? []
    }

    nonisolated private static func describe(_ p: ParsedQuery) -> String? {
        guard p.hasFilters else { return nil }
        var parts: [String] = []
        if !p.text.isEmpty { parts.append("“\(p.text)”") }
        if let a = p.after, let b = p.before {
            let end = b.addingTimeInterval(-1)
            parts.append(Calendar.current.isDate(a, inSameDayAs: end) ? a.formatted(date: .abbreviated, time: .omitted)
                         : "\(a.formatted(date: .abbreviated, time: .omitted)) – \(end.formatted(date: .abbreviated, time: .omitted))")
        }
        if let place = p.place { parts.append(place) }
        return parts.joined(separator: " · ")
    }

    // MARK: - Photo actions

    func explain(_ id: Int64) async -> Explanation? {
        let context: MatchContext
        switch mode {
        case .text(let q): context = .text(q)
        case .similar(let ref), .samePlace(let ref): context = .similar(ref)
        case .photo: context = .photo(tags: queryTags)
        case .browse, .cleanUp: context = .browse
        }
        return try? await services.engine.explain(id, context: context)
    }

    func hit(_ id: Int64?) -> SearchHit? { id.flatMap { id in hits.first { $0.id == id } } }

    /// Drops photos from the grid right away (after a delete); the index forgets them on the next scan.
    func removeHits(_ ids: Set<Int64>) {
        hits.removeAll { ids.contains($0.id) }
        selectedIDs.subtract(ids)
        if let s = selection, ids.contains(s) { selection = nil }
    }

    func open(_ hit: SearchHit) {
        if let url = PhotoRef(localID: hit.localID)?.fileURL { NSWorkspace.shared.open(url) }
        else { NSWorkspace.shared.open(URL(fileURLWithPath: "/System/Applications/Photos.app")) }
    }

    func revealInFinder(_ hit: SearchHit) {
        if let url = PhotoRef(localID: hit.localID)?.fileURL { NSWorkspace.shared.activateFileViewerSelecting([url]) }
    }

    /// Folders dropped on the window are added as sources; an image file searches by that photo.
    func handleDrop(_ urls: [URL]) {
        var dirs: [URL] = []
        for url in urls {
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue { dirs.append(url) }
            else if FolderScanner.extensions.contains(url.pathExtension.lowercased()) { searchByImage(url); return }
        }
        if !dirs.isEmpty { addFolders(dirs) }
    }
}
