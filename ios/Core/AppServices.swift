import BackgroundTasks
import Foundation

/// Process-wide, UI-independent services (shared by the UI, the BGProcessingTask and PhotoTools). The iOS counterpart
/// of the Mac's DesktopServices: the SQLite store and search engine, the Core ML encoder, the indexer, the "same place"
/// head, the keyword vocabulary and Clean Up.
actor AppServices {
    static let shared = AppServices()

    nonisolated let store: LibraryStore
    nonisolated let engine: SearchEngine
    nonisolated let reader: IndexReader?
    private var encoderTask: Task<SigLIPEncoder, Error>?
    private var indexerInstance: Indexer?
    private var placeIndexInstance: PlaceIndex?
    private var headFailed = false
    private var taggerInstance: Tagger?
    private var taggerFailed = false
    private var cleanupInstance: Cleanup?

    private init() {
        let store: LibraryStore
        do {
            store = try LibraryStore()
        } catch {
            // Application Support unavailable (should not happen): keep working with a throwaway index.
            store = try! LibraryStore(directory: FileManager.default.temporaryDirectory.appendingPathComponent("PhotoIndex"))
        }
        self.store = store
        engine = SearchEngine(store: store)
        reader = try? IndexReader(directory: store.directory)  // a second, read-only connection (Clean Up)
    }

    /// Loads the Core ML models once (first load compiles them for the Neural Engine, which takes a few seconds).
    func encoder() async throws -> SigLIPEncoder {
        if encoderTask == nil {
            encoderTask = Task.detached(priority: .userInitiated) {
                let encoder = try SigLIPEncoder()
                let explainer = try? ConceptExplainer(calibration: encoder.calibration)
                await self.engine.attach(encoder: encoder, explainer: explainer)
                try await self.engine.reload()
                return encoder
            }
        }
        do {
            return try await encoderTask!.value
        } catch {
            encoderTask = nil
            throw error
        }
    }

    func indexer() async throws -> Indexer {
        if let indexerInstance { return indexerInstance }
        let encoder = try await encoder()
        if let indexerInstance { return indexerInstance }  // another caller made it while the models loaded
        let place = placeIndex()
        let i = Indexer(store: store, engine: engine, encoder: encoder) { await place?.invalidate() }
        indexerInstance = i
        return i
    }

    var loadedIndexer: Indexer? { indexerInstance }

    /// Our trained "same place" head; nil when its weights aren't bundled (then "Same Place" is hidden).
    func placeIndex() -> PlaceIndex? {
        if let placeIndexInstance { return placeIndexInstance }
        guard !headFailed, let head = try? PlaceHead() else { headFailed = true; return nil }
        let p = PlaceIndex(head: head, store: store)
        placeIndexInstance = p
        return p
    }

    /// The keyword vocabulary behind the match card's chips; nil when its resources aren't bundled.
    func tagger() async -> Tagger? {
        if let taggerInstance { return taggerInstance }
        guard !taggerFailed, let calibration = try? await encoder().calibration else { return nil }
        guard let t = try? Tagger(calibration: calibration) else { taggerFailed = true; return nil }
        taggerInstance = t
        return t
    }

    /// Clean Up (docs/mac-app.md "Clean up"): the per-photo stats pass and the duplicate / blurry / screenshot groups.
    func cleanup() async throws -> Cleanup {
        if let cleanupInstance { return cleanupInstance }
        guard let reader else { throw SearchEngine.Failure.notIndexed }
        let calibration = try await encoder().calibration
        if let cleanupInstance { return cleanupInstance }  // another caller made it while we waited
        let c = try Cleanup(directory: store.directory, reader: reader, store: store, engine: engine, calibration: calibration) {
            await AppServices.shared.isIndexing()
        }
        cleanupInstance = c
        return c
    }

    var loadedCleanup: Cleanup? { cleanupInstance }

    func isIndexing() async -> Bool { await indexerInstance?.isBusy ?? false }
}

/// Indexing while the app is in the background: a BGProcessingTask (needs power, no network), registered in
/// Info.plist under BGTaskSchedulerPermittedIdentifiers. After indexing it measures photos for Clean Up.
enum BackgroundIndexing {
    static let identifier = "RLProjects.Photos.index"

    /// Call before the app finishes launching.
    static func register() {
        BGTaskScheduler.shared.register(forTaskWithIdentifier: identifier, using: nil) { task in
            guard let task = task as? BGProcessingTask else { return task.setTaskCompleted(success: false) }
            handle(task)
        }
    }

    static func schedule() {
        let request = BGProcessingTaskRequest(identifier: identifier)
        request.requiresExternalPower = true
        request.requiresNetworkConnectivity = false
        try? BGTaskScheduler.shared.submit(request)
    }

    private static func handle(_ task: BGProcessingTask) {
        schedule()  // keep going on later nights until the library is done
        let work = Task {
            let indexer = try? await AppServices.shared.indexer()
            await indexer?.runToCompletion()
            if !Task.isCancelled, let cleanup = try? await AppServices.shared.cleanup() {
                await cleanup.runToCompletion()  // one photo at a time, background priority, same pause rules
            }
            task.setTaskCompleted(success: !Task.isCancelled)
        }
        task.expirationHandler = {
            work.cancel()
            Task {
                await AppServices.shared.loadedIndexer?.stop()
                await AppServices.shared.loadedCleanup?.stop()
            }
        }
    }
}
