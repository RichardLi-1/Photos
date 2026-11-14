import Foundation

/// Process-wide services for the Mac app (the counterpart of ios/Core/AppServices.swift): the shared SQLite store and
/// search engine from ios/Core, the Core ML encoder, the "same place" head and the folder/Photos indexer.
/// The index lives in the app's sandbox container (Application Support), never next to the user's photos.
actor DesktopServices {
    nonisolated let store: LibraryStore
    nonisolated let engine: SearchEngine
    nonisolated let reader: IndexReader
    nonisolated let directory: URL
    private var encoderTask: Task<SigLIPEncoder, Error>?
    private var indexerInstance: DesktopIndexer?
    private var placeIndexInstance: PlaceIndex?
    private var headFailed = false
    private var taggerInstance: Tagger?
    private var keywordsInstance: PhotosKeywords?
    private var cleanupInstance: Cleanup?

    static let shared: DesktopServices = {
        do { return try DesktopServices(directory: LibraryStore.defaultDirectory()) } catch {
            // Application Support unavailable (should not happen): keep working with a throwaway index.
            return try! DesktopServices(directory: FileManager.default.temporaryDirectory.appendingPathComponent("PhotoIndex"))
        }
    }()

    init(directory: URL) throws {
        self.directory = directory
        store = try LibraryStore(directory: directory)
        engine = SearchEngine(store: store)
        reader = try IndexReader(directory: directory)
    }

    /// Loads the Core ML models once (the first load specialises them for the Neural Engine and takes a few seconds).
    func encoder() async throws -> SigLIPEncoder {
        if encoderTask == nil {
            let engine = engine
            encoderTask = Task.detached(priority: .userInitiated) {
                let encoder = try SigLIPEncoder()
                let explainer = try? ConceptExplainer(calibration: encoder.calibration)
                await engine.attach(encoder: encoder, explainer: explainer)
                try await engine.reload()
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

    func indexer() async throws -> DesktopIndexer {
        if let indexerInstance { return indexerInstance }
        let place = placeIndex()
        let i = DesktopIndexer(store: store, engine: engine, encoder: try await encoder(), reader: reader) {
            await place?.invalidate()
        }
        indexerInstance = i
        return i
    }

    /// The Photos keyword vocabulary; nil when its resources aren't bundled (then keyword features are hidden).
    func tagger() async -> Tagger? {
        if let taggerInstance { return taggerInstance }
        guard let calibration = try? await encoder().calibration, let t = try? Tagger(calibration: calibration) else { return nil }
        taggerInstance = t
        return t
    }

    /// Writes keywords into Apple Photos (off until the user turns it on in Settings).
    func photosKeywords() async -> PhotosKeywords? {
        if let keywordsInstance { return keywordsInstance }
        guard let tagger = await tagger(), let k = try? PhotosKeywords(directory: directory, reader: reader, tagger: tagger) else { return nil }
        keywordsInstance = k
        return k
    }

    /// Clean Up (docs/mac-app.md): the per-photo stats pass and the duplicate / blurry / screenshot groups.
    func cleanup() async throws -> Cleanup {
        if let cleanupInstance { return cleanupInstance }
        let calibration = try await encoder().calibration
        if let cleanupInstance { return cleanupInstance }  // another caller made it while we waited
        let c = try Cleanup(directory: directory, reader: reader, store: store, engine: engine, calibration: calibration) { [weak self] in
            await self?.isIndexing() ?? false
        }
        cleanupInstance = c
        return c
    }

    private func isIndexing() async -> Bool { await indexerInstance?.status.isBusy ?? false }

    /// nil when the head's weights aren't bundled (then "Same place" is hidden).
    func placeIndex() -> PlaceIndex? {
        if let placeIndexInstance { return placeIndexInstance }
        guard !headFailed, let head = try? PlaceHead() else { headFailed = true; return nil }
        let p = PlaceIndex(head: head, store: store)
        placeIndexInstance = p
        return p
    }
}
