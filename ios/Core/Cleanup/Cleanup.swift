import Accelerate
import CoreGraphics
import CryptoKit
import Foundation
import Photos

/// What a Clean Up group is about (docs/mac-app.md "Clean up").
enum CleanupKind: String, Sendable, CaseIterable, Identifiable {
    case exactDuplicate, nearDuplicate, blurry, screenshot, document, accidental
    var id: String { rawValue }
    /// Look-alikes where one photo is kept, vs photos flagged one by one.
    var isLookAlike: Bool { self == .exactDuplicate || self == .nearDuplicate }
}

/// One Clean Up group: duplicates/near-duplicates (keep one), or every photo flagged for one single-photo reason.
/// Every group explains itself: `summary` for the group, `reasons` per photo.
struct CleanupGroup: Identifiable, Sendable, Equatable {
    let id: String
    let kind: CleanupKind
    var photos: [SearchHit]
    var keep: Int64?               // the pre-selected photo to keep (look-alikes only)
    var summary: [String]
    var reasons: [Int64: String] = [:]
    var confidence: Float
    var burst = false
}

/// Photos you may not need: a port of search/photosearch/cleanup.py. Nothing here deletes anything.
///
/// Signals, all on this device (shared by the Mac and iOS apps):
/// - per-photo stats (content hash, Laplacian + edge-width sharpness, luminance, a "finger on the lens" blob) from a
///   384 px decode, computed by a low-priority, resumable pass after indexing and kept in cleanup.sqlite next to the
///   index. The pass pauses like the indexer (too hot, Low Power Mode, low battery or disk) and while the indexer runs.
/// - the stored SigLIP vectors: cosine for near-duplicates and bursts; zero-shot prompts against ordinary subjects
///   (the bundled "why it matched" concepts) for screenshots, documents and accidental shots; and the "defect vs on
///   purpose" veto that keeps soft-focus art out of Blurry.
actor Cleanup {
    struct Status: Sendable, Equatable {
        enum State: Sendable, Equatable { case idle, running, paused(String), finished }
        var state: State = .idle
        var measured = 0
        var total = 0
        var isBusy: Bool { if case .running = state { true } else { false } }
    }

    /// Per-photo pixel stats (cleanup.py `photo_stats`, the columns the rules below use).
    struct Stats: Sendable {
        var hash: String?
        var bytes: Int?
        var width = 0, height = 0
        var lapVar: Float = 0, lapTileMax: Float = 0
        var lumaMean: Float = 0, p05: Float = 0, p999: Float = 0
        var fracDark: Float = 0, fracBright: Float = 0, fracLit: Float = 0
        var edgeN = 0
        var edgeRatio: Float?, edgeRatioX: Float?, edgeRatioY: Float?
        var finger: Float = 0
    }

    static let version = 1  // bump when Stats changes: older rows are recomputed
    static let side = 384   // every photo is measured at this long side so sharpness numbers compare across sources

    private let db: SQLite
    private let reader: IndexReader
    private let store: LibraryStore
    private let engine: SearchEngine
    private let calibration: SigLIPEncoder.Calibration
    private let isIndexing: @Sendable () async -> Bool
    private var task: Task<Void, Never>?
    private var status = Status()
    private var continuations: [UUID: AsyncStream<Status>.Continuation] = [:]
    private var generation = 0                 // bumped per saved batch: invalidates `cached`
    private var cached: (key: String, groups: [CleanupGroup])?
    private var removed = Set<String>()        // deleted this session, still in the index until the next scan
    private var prompts: CleanupPrompts?
    private var explainer: ConceptExplainer?

    init(directory: URL, reader: IndexReader, store: LibraryStore, engine: SearchEngine, calibration: SigLIPEncoder.Calibration,
         isIndexing: @escaping @Sendable () async -> Bool) throws {
        db = try SQLite(path: directory.appendingPathComponent("cleanup.sqlite").path)
        self.reader = reader; self.store = store; self.engine = engine; self.calibration = calibration; self.isIndexing = isIndexing
        try db.execute("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS photo_stats (
              id INTEGER PRIMARY KEY, local_id TEXT NOT NULL, hash TEXT, bytes INT, w INT, h INT,
              lap_var REAL, lap_tile_max REAL, luma_mean REAL, p05 REAL, p999 REAL,
              frac_dark REAL, frac_bright REAL, frac_lit REAL,
              edge_n INT, edge_ratio REAL, edge_ratio_x REAL, edge_ratio_y REAL, finger REAL,
              err TEXT, version INT NOT NULL);
            CREATE INDEX IF NOT EXISTS photo_stats_hash ON photo_stats(hash);
            """)
    }

    func updates() -> AsyncStream<Status> {
        let id = UUID()
        return AsyncStream { c in
            c.yield(status)
            continuations[id] = c
            c.onTermination = { [weak self] _ in Task { await self?.drop(id) } }
        }
    }

    private func drop(_ id: UUID) { continuations[id] = nil }

    private func publish(_ change: (inout Status) -> Void) {
        change(&status)
        for c in continuations.values { c.yield(status) }
    }

    // MARK: - Stats pass

    /// Measures every indexed photo that has no current stats. Safe to call repeatedly (e.g. after each indexing pass).
    func start() {
        guard task == nil else { return }
        task = Task(priority: .background) { await run(); task = nil }
    }

    func stop() { task?.cancel() }

    /// Runs one stats pass to the end or until cancelled (iOS's BGProcessingTask).
    func runToCompletion() async {
        start()
        await task?.value
    }

    private func run() async {
        publish { $0.state = .running }
        do {
            let done = try measured()
            let known = try await reader.known()
            let total = try await store.counts().embedded
            var count = done.filter { known[$0.value] != nil }.count
            publish { $0.total = total; $0.measured = min(count, total) }
            var seen = Set<Int64>()
            var after: Int64 = 0
            while !Task.isCancelled {
                let page = try await reader.embedded(prefix: "", after: after, limit: 200)
                guard let last = page.last else { break }
                after = last.id
                seen.formUnion(page.map(\.id))
                let todo = page.filter { done[$0.id] != $0.localID }
                for start in stride(from: 0, to: todo.count, by: 8) {
                    try await waitUntilAllowed()
                    var rows: [(id: Int64, localID: String, stats: Stats?, error: String?)] = []
                    for p in todo[start..<min(start + 8, todo.count)] where !Task.isCancelled {
                        let info = known[p.localID]?.info
                        let localID = p.localID
                        // One photo at a time, off the actor, at background priority (a 16 GB Mac panicked under parallel load).
                        let r = await Task.detached(priority: .background) {
                            await Self.measure(localID: localID, width: info?.width ?? 0, height: info?.height ?? 0)
                        }.value
                        rows.append((p.id, p.localID, r.stats, r.error))
                    }
                    try save(rows)
                    generation += 1
                    count += rows.count
                    publish { $0.measured = min(count, total) }
                }
            }
            if !Task.isCancelled {
                try prune(keeping: seen)
                publish { $0.state = .finished; $0.measured = $0.total }
            }
        } catch {
            publish { $0.state = .idle }  // cancelled or storage failure; the next pass resumes from the database
        }
    }

    /// Same pause rules as the indexer (`DesktopIndexer` on the Mac, `DeviceConditions` on iOS), plus: never while the
    /// indexer itself is running.
    private func waitUntilAllowed() async throws {
        while true {
            try Task.checkCancellation()
            var reason: String?
            #if os(macOS)
            let info = ProcessInfo.processInfo
            if await isIndexing() { reason = String(localized: "Waiting for indexing") }
            else if info.thermalState == .serious || info.thermalState == .critical { reason = String(localized: "Mac is hot") }
            else if info.isLowPowerModeEnabled { reason = String(localized: "Low Power Mode") }
            else if let free = try? URL.applicationSupportDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
                .volumeAvailableCapacityForImportantUsage, free < 1_000_000_000 { reason = String(localized: "Disk almost full") }
            #else
            if await isIndexing() { reason = String(localized: "Waiting for indexing") }
            else if let pause = await DeviceConditions.pauseReason() {
                switch pause {
                case .thermal: reason = String(localized: "Cooling down")
                case .lowPower: reason = String(localized: "Low Power Mode")
                case .lowBattery: reason = String(localized: "Low battery")
                case .lowDisk: reason = String(localized: "Storage almost full")
                case .userPaused: reason = String(localized: "Paused")
                }
            }
            #endif
            guard let reason else {
                if status.state != .running { publish { $0.state = .running } }
                return
            }
            publish { $0.state = .paused(reason) }
            try await Task.sleep(for: .seconds(30))
        }
    }

    private func measured() throws -> [Int64: String] {
        var out: [Int64: String] = [:]
        try db.each("SELECT id, local_id FROM photo_stats WHERE version=?", [.int(Int64(Self.version))]) { r in
            if let id = r[0].int, let local = r[1].string { out[id] = local }
        }
        return out
    }

    private func save(_ rows: [(id: Int64, localID: String, stats: Stats?, error: String?)]) throws {
        guard !rows.isEmpty else { return }
        func real(_ v: Float?) -> SQLite.Value { v.map { SQLite.Value.real(Double($0)) } ?? SQLite.Value.null }
        try db.transaction {  // one short transaction per batch
            for r in rows {
                let s = r.stats
                try db.run("""
                    INSERT OR REPLACE INTO photo_stats (id, local_id, hash, bytes, w, h, lap_var, lap_tile_max, luma_mean, p05, p999,
                      frac_dark, frac_bright, frac_lit, edge_n, edge_ratio, edge_ratio_x, edge_ratio_y, finger, err, version)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """, [.int(r.id), .text(r.localID), SQLite.Value(s?.hash), s?.bytes.map { SQLite.Value.int(Int64($0)) } ?? SQLite.Value.null,
                          .int(Int64(s?.width ?? 0)), .int(Int64(s?.height ?? 0)),
                          real(s?.lapVar), real(s?.lapTileMax), real(s?.lumaMean), real(s?.p05), real(s?.p999),
                          real(s?.fracDark), real(s?.fracBright), real(s?.fracLit), .int(Int64(s?.edgeN ?? 0)),
                          real(s?.edgeRatio), real(s?.edgeRatioX), real(s?.edgeRatioY), real(s?.finger),
                          SQLite.Value(r.error), .int(Int64(Self.version))])
            }
        }
    }

    /// Drops stats of photos no longer in the index.
    private func prune(keeping ids: Set<Int64>) throws {
        let stale = try db.query("SELECT id FROM photo_stats").compactMap { $0[0].int }.filter { !ids.contains($0) }
        guard !stale.isEmpty else { return }
        try db.transaction { for id in stale { try db.run("DELETE FROM photo_stats WHERE id=?", [.int(id)]) } }
        generation += 1
    }

    /// Current stats for photos whose index row still holds the same localID (a re-added photo gets a new id).
    private func loadStats(_ current: [Int64: String]) throws -> [Int64: Stats] {
        var out: [Int64: Stats] = [:]
        try db.each("""
            SELECT id, local_id, hash, bytes, w, h, lap_var, lap_tile_max, luma_mean, p05, p999, frac_dark, frac_bright, frac_lit,
              edge_n, edge_ratio, edge_ratio_x, edge_ratio_y, finger FROM photo_stats WHERE version=? AND err IS NULL
            """, [.int(Int64(Self.version))]) { r in
            guard let id = r[0].int, let local = r[1].string, current[id] == local else { return }
            func f(_ i: Int) -> Float? { r[i].double.map { Float($0) } }
            out[id] = Stats(hash: r[2].string, bytes: r[3].int.map { Int($0) }, width: Int(r[4].int ?? 0), height: Int(r[5].int ?? 0),
                            lapVar: f(6) ?? 0, lapTileMax: f(7) ?? 0, lumaMean: f(8) ?? 0, p05: f(9) ?? 0, p999: f(10) ?? 255,
                            fracDark: f(11) ?? 0, fracBright: f(12) ?? 0, fracLit: f(13) ?? 0, edgeN: Int(r[14].int ?? 0),
                            edgeRatio: f(15), edgeRatioX: f(16), edgeRatioY: f(17), finger: f(18) ?? 0)
        }
        return out
    }

    // MARK: - Measuring one photo (CPU only)

    static func measure(localID: String, width: Int, height: Int) async -> (stats: Stats?, error: String?) {
        #if os(macOS)
        guard let ref = PhotoRef(localID: localID) else { return (nil, "unknown photo") }
        let hashed: (hash: String, bytes: Int)?
        switch ref {
        case .file(let url): hashed = fileHash(url)
        case .asset(let id): hashed = await assetHash(id)
        }
        let decoded = await ref.cgImage(maxSide: side)
        #else
        // iOS indexes only the Photos library: every localID is a PHAsset localIdentifier.
        guard let asset = PhotoLibrary.shared.assets([localID]).first else { return (nil, "unknown photo") }
        let hashed = await assetHash(localID)
        let decoded = await PhotoLibrary.shared.cgImage(for: asset, maxSide: CGFloat(side))
        #endif
        guard let image = decoded else { return (nil, "unreadable") }
        guard var s = PixelStats.measure(image) else { return (nil, "too small") }
        s.hash = hashed?.hash
        s.bytes = hashed?.bytes
        s.width = width > 0 ? width : image.width
        s.height = height > 0 ? height : image.height
        return (s, nil)
    }

    /// SHA-1 of the file's bytes (cleanup.py's exact-duplicate key), read in 1 MB chunks.
    private static func fileHash(_ url: URL) -> (hash: String, bytes: Int)? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        var hasher = Insecure.SHA1()
        var n = 0
        while let chunk = try? handle.read(upToCount: 1 << 20), !chunk.isEmpty {
            hasher.update(data: chunk)
            n += chunk.count
        }
        return (hex(hasher.finalize()), n)
    }

    /// SHA-1 of the Photos original, streamed by PhotoKit. Never downloads: iCloud-only originals get no hash.
    private static func assetHash(_ id: String) async -> (hash: String, bytes: Int)? {
        guard let asset = PHAsset.fetchAssets(withLocalIdentifiers: [id], options: nil).firstObject else { return nil }
        let resources = PHAssetResource.assetResources(for: asset)
        guard let resource = resources.first(where: { $0.type == .photo }) ?? resources.first else { return nil }
        let options = PHAssetResourceRequestOptions()
        options.isNetworkAccessAllowed = false
        let box = HashBox()
        return await withCheckedContinuation { c in
            _ = PHAssetResourceManager.default().requestData(for: resource, options: options, dataReceivedHandler: { data in
                box.add(data)
            }, completionHandler: { error in
                c.resume(returning: error == nil ? box.result() : nil)
            })
        }
    }

    fileprivate static func hex<D: Sequence>(_ digest: D) -> String where D.Element == UInt8 {
        digest.map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - Groups

    /// Photos deleted from the Clean Up view: hidden until the next scan drops them from the index.
    func forget(_ localIDs: [String]) { removed.formUnion(localIDs) }

    /// Every Clean Up group: exact duplicates, near-duplicates/bursts, then blurry, screenshots, documents and accidental
    /// shots. One pass over all vectors (a few seconds on a big library); cached until photos or stats change.
    func groups() async throws -> [CleanupGroup] {
        let dim = SigLIPEncoder.dim
        var ids: [Int64] = [], localIDs: [String] = [], matrix: [Float] = []
        var after: Int64 = 0
        while true {
            let page = try await reader.embedded(prefix: "", after: after, limit: 1000)
            guard let last = page.last else { break }
            after = last.id
            for p in page where p.vector.count == dim && !removed.contains(p.localID) {
                ids.append(p.id); localIDs.append(p.localID); matrix += p.vector
            }
        }
        let key = "\(ids.count)/\(after)/\(generation)/\(removed.count)"
        if let cached, cached.key == key { return cached.groups }

        let stats = try loadStats(Dictionary(zip(ids, localIDs), uniquingKeysWith: { a, _ in a }))
        let known = try await reader.known()
        if explainer == nil { explainer = try? ConceptExplainer(calibration: calibration) }
        let prompts = try await promptBank()
        let detector = CleanupDetector(ids: ids, localIDs: localIDs, matrix: matrix, stats: stats,
                                       taken: localIDs.map { known[$0]?.info.taken?.timeIntervalSince1970 },
                                       lat: localIDs.map { known[$0]?.info.lat }, lon: localIDs.map { known[$0]?.info.lon },
                                       prompts: prompts, explainer: explainer, scale: calibration.logit_scale, bias: calibration.logit_bias)
        let store = store
        let groups = await Task.detached(priority: .utility) {
            await detector.run { ids in
                // OCR length, only for the few photos whose text-kind verdict depends on it
                var out: [Int64: Int] = [:]
                for start in stride(from: 0, to: ids.count, by: 500) {
                    let records = (try? await store.records(Array(ids[start..<min(start + 500, ids.count)]))) ?? []
                    for r in records { out[r.id] = r.ocr?.count ?? 0 }
                }
                return out
            }
        }.value
        cached = (key, groups)
        return groups
    }

    private func promptBank() async throws -> CleanupPrompts {
        if let prompts { return prompts }
        var texts: [String] = [], kinds: [String] = []
        for (kind, list) in CleanupPrompts.positive { for t in list { texts.append(t); kinds.append(kind) } }
        for t in CleanupPrompts.blurDefect { texts.append(t); kinds.append("blurry.defect") }
        for t in CleanupPrompts.blurOnPurpose { texts.append(t); kinds.append("blurry.ok") }
        var matrix: [Float] = []
        for t in texts { matrix += try await engine.embed(text: t) }
        let p = CleanupPrompts(texts: texts, kinds: kinds, matrix: matrix)
        prompts = p
        return p
    }
}

/// Accumulates PhotoKit's data chunks into a SHA-1 (callbacks arrive on PhotoKit's queue).
private final class HashBox: @unchecked Sendable {
    private let lock = NSLock()
    private var hasher = Insecure.SHA1()
    private var count = 0

    func add(_ data: Data) {
        lock.lock(); defer { lock.unlock() }
        hasher.update(data: data)
        count += data.count
    }

    func result() -> (hash: String, bytes: Int) {
        lock.lock(); defer { lock.unlock() }
        return (Cleanup.hex(hasher.finalize()), count)
    }
}

// MARK: - Zero-shot prompts

/// cleanup.py PROMPTS / CONTRAST (the kinds the apps show), embedded once per launch with the text encoder.
struct CleanupPrompts: Sendable {
    static let positive: [(String, [String])] = [
        ("screenshot", ["a screenshot of a phone screen", "a screenshot of a computer screen", "a screenshot of a website",
                        "a screenshot of a text message conversation", "a screenshot of an app user interface"]),
        ("receipt", ["a photo of a receipt", "a printed shopping receipt with prices", "a restaurant bill", "an invoice"]),
        ("document", ["a photo of a document", "a scanned page of text", "a photo of a printed page of text",
                      "a paper form filled in", "a photo of a typed letter"]),
        ("whiteboard", ["a photo of a whiteboard", "a whiteboard with handwritten notes", "a classroom blackboard covered in notes",
                        "a photo of a presentation slide on a projector screen"]),
        ("accidental", ["an accidental photo taken inside a pocket", "an accidental blurry photo of the floor",
                        "an accidental photo of the ceiling", "a finger covering the camera lens",
                        "a photo taken by mistake showing nothing", "a completely black photo", "a motion blurred accidental photo"]),
    ]
    static let textKinds = ["screenshot", "receipt", "document", "whiteboard"]
    /// Quality defect: the defect wording must beat the "done on purpose" wording (the veto on the pixel stats).
    static let blurDefect = ["a blurry out of focus photo", "a photo ruined by camera shake", "a shaky blurry snapshot"]
    static let blurOnPurpose = ["a sharp photo", "a photo of fog", "a minimalist photo of the sky", "a long exposure photo",
                                "a photo with a sharp subject and a softly blurred background", "an artistic soft focus photo"]
    /// Ordinary-subject competitors = the bundled concepts minus those that overlap a category on purpose.
    static let overlap: Set<String> = ["document", "receipt", "newspaper", "notebook", "book", "menu", "sign with text", "poster",
                                       "map", "laptop", "phone", "black and white photo", "dark moody photo"]

    let texts: [String]
    let kinds: [String]
    let matrix: [Float]  // texts.count × dim
}

// MARK: - Pixel stats

/// cleanup.py `pixel_stats`, on an sRGB render of the ≤384 px decode (luma as PIL's "L": 0.299 R + 0.587 G + 0.114 B).
enum PixelStats {
    static func measure(_ image: CGImage) -> Cleanup.Stats? {
        guard let rendered = rgba(image, maxSide: Cleanup.side) else { return nil }
        let (px, w, h) = rendered
        guard w >= 8, h >= 8 else { return nil }
        let n = w * h
        var s = Cleanup.Stats()
        var g = [Float](repeating: 0, count: n)
        var hist = [Int](repeating: 0, count: 256)
        var sum = 0.0
        for i in 0..<n {
            let v = min(255, (0.299 * Float(px[4 * i]) + 0.587 * Float(px[4 * i + 1]) + 0.114 * Float(px[4 * i + 2])).rounded())
            g[i] = v
            hist[Int(v)] += 1
            sum += Double(v)
        }
        let mean = sum / Double(n)
        s.lumaMean = Float(mean)
        s.p05 = percentile(hist, n, 5)
        s.p999 = percentile(hist, n, 99.9)
        s.fracDark = Float(hist[0..<20].reduce(0, +)) / Float(n)
        s.fracBright = Float(hist[246...].reduce(0, +)) / Float(n)
        s.fracLit = Float(hist[129...].reduce(0, +)) / Float(n)

        // Laplacian: global variance, best of a 4×4 grid of tiles, and |L| (zero on the border) for edge sharpness
        let hl = h - 2, wl = w - 2
        let rowTile = bands(hl, 4), colTile = bands(wl, 4)
        var tileSum = [Double](repeating: 0, count: 16), tileSq = tileSum, tileN = tileSum
        var lsum = 0.0, lsq = 0.0
        var alap = [Float](repeating: 0, count: n)
        for y in 1..<(h - 1) {
            for x in 1..<(w - 1) {
                let i = y * w + x
                let l = 4 * g[i] - g[i - w] - g[i + w] - g[i - 1] - g[i + 1]
                alap[i] = abs(l)
                let d = Double(l)
                lsum += d; lsq += d * d
                let t = rowTile[y - 1] * 4 + colTile[x - 1]
                tileSum[t] += d; tileSq[t] += d * d; tileN[t] += 1
            }
        }
        let ln = Double(hl * wl)
        s.lapVar = Float(lsq / ln - (lsum / ln) * (lsum / ln))
        var tileMax = 0.0
        for t in 0..<16 where tileN[t] > 0 {
            let m = tileSum[t] / tileN[t]
            tileMax = max(tileMax, tileSq[t] / tileN[t] - m * m)
        }
        s.lapTileMax = Float(tileMax)

        // Edge width: |2nd derivative| / |1st derivative| at the strongest edges (contrast-independent)
        var gx = [Float](repeating: 0, count: n), gy = gx, mag = gx, dxx = gx, dyy = gx
        for y in 0..<h {
            for x in 1..<(w - 1) {
                let i = y * w + x
                gx[i] = (g[i + 1] - g[i - 1]) / 2
                dxx[i] = abs(g[i + 1] - 2 * g[i] + g[i - 1])
            }
        }
        for y in 1..<(h - 1) {
            for x in 0..<w {
                let i = y * w + x
                gy[i] = (g[i + w] - g[i - w]) / 2
                dyy[i] = abs(g[i + w] - 2 * g[i] + g[i - w])
            }
        }
        for i in 0..<n { mag[i] = (gx[i] * gx[i] + gy[i] * gy[i]).squareRoot() }
        let both = edgeRatio(mag, max3(max3(alap, w, h, alongX: false), w, h, alongX: true))
        s.edgeRatio = both.ratio
        s.edgeN = both.n
        s.edgeRatioX = edgeRatio(gx, max3(dxx, w, h, alongX: true)).ratio  // motion blur smears one direction only
        s.edgeRatioY = edgeRatio(gy, max3(dyy, w, h, alongX: false)).ratio

        if let small = rgba(image, maxSide: 96) { s.finger = finger(small.0, small.1, small.2) }
        return s
    }

    /// Upright RGBX pixels with the long side scaled down to `maxSide` (at least 8 px per side).
    static func rgba(_ image: CGImage, maxSide: Int) -> ([UInt8], Int, Int)? {
        let scale = min(1, Double(maxSide) / Double(max(image.width, image.height, 1)))
        let w = max(8, Int((Double(image.width) * scale).rounded())), h = max(8, Int((Double(image.height) * scale).rounded()))
        guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        var px = [UInt8](repeating: 0, count: w * h * 4)
        let ok = px.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                      space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            ctx.interpolationQuality = .medium
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return ok ? (px, w, h) : nil
    }

    /// numpy-style linear-interpolated percentile of 8-bit values from their histogram.
    static func percentile(_ hist: [Int], _ n: Int, _ q: Double) -> Float {
        let pos = q / 100 * Double(n - 1)
        let lo = Int(pos.rounded(.down))
        func value(at k: Int) -> Int {
            var c = 0
            for (v, count) in hist.enumerated() { c += count; if c > k { return v } }
            return 255
        }
        let a = value(at: lo), b = value(at: min(n - 1, lo + 1))
        return Float(Double(a) + (pos - Double(lo)) * Double(b - a))
    }

    /// Band index (0..<parts) of each of `length` positions, splitting like numpy's `i * length // parts`.
    static func bands(_ length: Int, _ parts: Int) -> [Int] {
        var out = [Int](repeating: parts - 1, count: max(length, 0))
        for p in 0..<parts { for i in (p * length / parts)..<((p + 1) * length / parts) { out[i] = p } }
        return out
    }

    /// Max over each pixel and its two neighbours along one axis.
    static func max3(_ a: [Float], _ w: Int, _ h: Int, alongX: Bool) -> [Float] {
        var out = a
        let step = alongX ? 1 : w
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x
                let hasPrev = alongX ? x > 0 : y > 0, hasNext = alongX ? x < w - 1 : y < h - 1
                if hasPrev { out[i] = max(out[i], a[i - step]) }
                if hasNext { out[i] = max(out[i], a[i + step]) }
            }
        }
        return out
    }

    /// cleanup.py `_edge_ratio`: a step edge blurred with width s scores ~1/s, so in-focus photos land around 1.7–3 and
    /// blurred ones below 0.8. nil with fewer than 20 strong edges.
    static func edgeRatio(_ d1: [Float], _ d2: [Float]) -> (ratio: Float?, n: Int) {
        let a = d1.map { abs($0) }
        let sorted = a.sorted()
        let pos = 0.99 * Double(sorted.count - 1)
        let lo = Int(pos), hi = min(lo + 1, sorted.count - 1)
        let p99 = sorted[lo] + Float(pos - Double(lo)) * (sorted[hi] - sorted[lo])
        let threshold = max(p99, 8)
        var n = 0, s1 = 0.0, s2 = 0.0
        for i in a.indices where a[i] >= threshold { n += 1; s1 += Double(a[i]); s2 += Double(d2[i]) }
        guard n >= 20 else { return (nil, n) }
        return (Float((s2 / Double(n)) / (s1 / Double(n) + 1e-6)), n)
    }

    /// cleanup.py `_finger`: share of an edge cell (3×3 grid) covered by a smooth, warm, skin-like blob, minus the same
    /// share in the centre. A finger over the lens is a soft orange/red/brown blob creeping in from a border.
    static func finger(_ px: [UInt8], _ w: Int, _ h: Int) -> Float {
        let n = w * h
        var luma = [Float](repeating: 0, count: n)
        var warm = [Bool](repeating: false, count: n)
        for i in 0..<n {
            let r = Float(px[4 * i]), g = Float(px[4 * i + 1]), b = Float(px[4 * i + 2])
            warm[i] = r > 60 && r > g + 12 && g >= b - 5 && r - b > 35
            luma[i] = 0.299 * r + 0.587 * g + 0.114 * b
        }
        let rowCell = bands(h, 3), colCell = bands(w, 3)
        var hits = [Double](repeating: 0, count: 9), counts = hits
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x
                let dx = x == 0 ? luma[i + 1] - luma[i] : x == w - 1 ? luma[i] - luma[i - 1] : (luma[i + 1] - luma[i - 1]) / 2
                let dy = y == 0 ? luma[i + w] - luma[i] : y == h - 1 ? luma[i] - luma[i - w] : (luma[i + w] - luma[i - w]) / 2
                let cell = rowCell[y] * 3 + colCell[x]
                counts[cell] += 1
                if warm[i] && (dx * dx + dy * dy).squareRoot() < 6 { hits[cell] += 1 }
            }
        }
        let share = (0..<9).map { counts[$0] > 0 ? hits[$0] / counts[$0] : 0 }
        let centre = share[4]
        return Float((share.enumerated().filter { $0.offset != 4 }.map(\.element).max() ?? 0) - centre)
    }
}

// MARK: - Detection

/// cleanup.py `Detector`: all candidates in one pass. Thresholds are cleanup.py's `T` (calibrated on synthetic
/// degradations of library photos and checked on contact sheets; see search/NOTES.md).
struct CleanupDetector: Sendable {
    let ids: [Int64]
    let localIDs: [String]
    let matrix: [Float]  // ids.count × dim, unit rows
    let stats: [Int64: Cleanup.Stats]
    let taken: [Double?]
    let lat: [Double?]
    let lon: [Double?]
    let prompts: CleanupPrompts
    let explainer: ConceptExplainer?
    let scale: Float, bias: Float

    static let burstCos: Float = 0.95       // same session, shot within burstWindow
    static let burstWindow = 120.0
    static let globalCos: Float = 0.978     // different sessions or no timestamps: stricter
    static let linkSlack: Float = 0.02      // every pair inside a group must be within this of the group's threshold
    static let edgeNMin = 100               // need real edges before judging focus
    static let blurEdgeRatio: Float = 1.0   // defocus: in-focus photos ≥ 1.3, 1.5 px blur ≤ 0.7
    static let blurDirRatio: Float = 0.7    // motion blur along one axis
    static let blurVeto: Float = 1.0        // logits by which the defect wording must win
    static let darkMean: Float = 30, darkP999: Float = 50
    static let accMargin: Float = 1.0       // accidental prompt must beat every ordinary subject by this much
    static let textP: Float = 0.05          // text kinds: calibrated probability needed (a third with dense OCR text)
    static let ocrDense = 80                // characters of OCR text that count as "text-heavy"
    static let finger: Float = 0.5

    private var dim: Int { SigLIPEncoder.dim }

    func run(ocrLength: @Sendable ([Int64]) async -> [Int64: Int]) async -> [CleanupGroup] {
        guard !ids.isEmpty else { return [] }
        let (exact, copies) = exactDuplicates()
        var out = exact.sorted { $0.photos.count > $1.photos.count }
        out += nearDuplicates(skipping: copies).sorted { $0.confidence > $1.confidence }
        out += await singles(ocrLength: ocrLength)
        return out
    }

    private func hit(_ row: Int) -> SearchHit { SearchHit(id: ids[row], localID: localIDs[row], score: nil) }
    private static func isLibrary(_ localID: String) -> Bool {
        #if os(macOS)
        localID.hasPrefix(PhotoRef.assetPrefix)
        #else
        true  // iOS: everything indexed is in the Photos library
        #endif
    }
    private static func f(_ x: Float, _ digits: Int = 2) -> String { Double(x).formatted(.number.precision(.fractionLength(digits))) }

    /// Which photo of a group to keep: in focus, well exposed, large (cleanup.py `quality`).
    func quality(_ id: Int64) -> Float {
        guard let s = stats[id] else { return -1e9 }
        var q = log1p(s.lapTileMax) + 0.5 * log1p(s.lapVar) + min(s.edgeRatio ?? 0, 3)
        q -= 3 * max(0, s.fracDark - 0.25) + 3 * max(0, s.fracBright - 0.10)
        q += 0.15 * log(Float(max(1, s.width * s.height)))
        return q
    }

    // MARK: Exact duplicates

    /// Identical bytes. Keeps a Photos-library copy when there is one (folder copies can't be deleted here), else the first.
    private func exactDuplicates() -> ([CleanupGroup], Set<Int>) {
        var byHash: [String: [Int]] = [:]
        for row in ids.indices { if let h = stats[ids[row]]?.hash { byHash[h, default: []].append(row) } }
        var groups: [CleanupGroup] = [], copies = Set<Int>()
        for (hash, rows) in byHash where rows.count > 1 {
            let keep = rows.first { Self.isLibrary(localIDs[$0]) } ?? rows[0]
            copies.formUnion(rows.filter { $0 != keep })
            let why = Self.isLibrary(localIDs[keep]) && rows.contains { !Self.isLibrary(localIDs[$0]) }
                ? String(localized: "Keeping the copy in your Photos library.") : String(localized: "Keeping the first one added.")
            groups.append(CleanupGroup(id: "exact-\(hash)", kind: .exactDuplicate, photos: rows.map(hit), keep: ids[keep],
                                       summary: [String(localized: "\(rows.count) files with identical contents."), why],
                                       confidence: 0.99))
        }
        return (groups, copies)
    }

    // MARK: Near-duplicates and bursts

    private func nearDuplicates(skipping copies: Set<Int>) -> [CleanupGroup] {
        let n = ids.count, dim = self.dim
        let session = SearchMath.sessions(taken: taken, lat: lat, lon: lon)
        func isBurst(_ a: Int, _ b: Int) -> Bool {
            guard session[a] >= 0, session[a] == session[b], let ta = taken[a], let tb = taken[b] else { return false }
            return abs(ta - tb) <= Self.burstWindow
        }
        let lo = min(Self.burstCos, Self.globalCos)
        var pairs: [(s: Float, a: Int, b: Int, burst: Bool)] = []
        let chunk = 256
        matrix.withUnsafeBufferPointer { xp in
            guard let base = xp.baseAddress else { return }
            var block = [Float](repeating: 0, count: n * chunk)
            var chunkT = [Float](repeating: 0, count: dim * chunk)
            for i0 in stride(from: 0, to: n, by: chunk) {
                let c = min(chunk, n - i0), rest = n - i0
                // rows i0..<i0+c transposed (dim × c), then rows i0..<n (rest × dim) times it → rest × c similarities
                vDSP_mtrans(base + i0 * dim, 1, &chunkT, 1, vDSP_Length(dim), vDSP_Length(c))
                vDSP_mmul(base + i0 * dim, 1, chunkT, 1, &block, 1, vDSP_Length(rest), vDSP_Length(c), vDSP_Length(dim))
                for jr in 0..<rest {
                    let j = i0 + jr
                    if copies.contains(j) { continue }
                    for a in 0..<c where i0 + a < j {
                        let s = block[jr * c + a]
                        guard s >= lo else { continue }
                        let i = i0 + a
                        if copies.contains(i) { continue }
                        let burst = isBurst(i, j)
                        if s >= (burst ? Self.burstCos : Self.globalCos) { pairs.append((s, i, j, burst)) }
                    }
                }
            }
        }
        func dot(_ a: Int, _ b: Int) -> Float {
            matrix.withUnsafeBufferPointer { xp -> Float in
                var r: Float = 0
                vDSP_dotpr(xp.baseAddress! + a * dim, 1, xp.baseAddress! + b * dim, 1, &r, vDSP_Length(dim))
                return r
            }
        }

        // Complete-ish linkage: strongest pairs first; two groups merge only if every cross pair is similar enough, so
        // A~B, B~C never drags in an unrelated C (union-find chained 17 textures into one group in the prototype).
        pairs.sort { $0.s > $1.s }
        var groupOf: [Int: Int] = [:], members: [Int: [Int]] = [:], burstOf: [Int: Bool] = [:]
        for p in pairs {
            let ga = groupOf[p.a] ?? p.a, gb = groupOf[p.b] ?? p.b
            if ga == gb { continue }
            let a = members[ga] ?? [p.a], b = members[gb] ?? [p.b]
            let need = (p.burst ? Self.burstCos : Self.globalCos) - Self.linkSlack
            if a.count * b.count > 1, a.contains(where: { x in b.contains { dot(x, $0) < need } }) { continue }
            let g = members[ga] != nil ? ga : members[gb] != nil ? gb : ga
            let merged = a + b
            for m in merged { groupOf[m] = g }
            let burst = (burstOf[ga] ?? true) && (burstOf[gb] ?? true) && p.burst
            members[ga] = nil; members[gb] = nil
            members[g] = merged
            burstOf[g] = burst
        }

        return members.map { g, unsorted -> CleanupGroup in
            let rows = unsorted.sorted { ids[$0] < ids[$1] }
            var smin: Float = 1
            for x in rows.indices { for y in rows.indices where y > x { smin = min(smin, dot(rows[x], rows[y])) } }
            let burst = burstOf[g] ?? false
            let q = Dictionary(uniqueKeysWithValues: rows.map { (ids[$0], quality(ids[$0])) })
            // Keep the best Photos-library photo when there is one: folder photos are never deleted anyway, and the
            // photo kept in Photos shouldn't be a worse one just because a sharper copy sits in a folder.
            let library = rows.filter { Self.isLibrary(localIDs[$0]) }
            let pool = library.isEmpty ? rows : library
            let keepRow = pool.max { q[ids[$0]]! < q[ids[$1]]! || (q[ids[$0]]! == q[ids[$1]]! && ids[$0] > ids[$1]) }!
            let keep = ids[keepRow]
            let runnerUp = pool.filter { $0 != keepRow }.map { q[ids[$0]]! }.max() ?? -1e9
            let why: String
            if library.count == 1 && rows.count > 1 {
                why = String(localized: "Keeping the one in your Photos library; the others are in folders.")
            } else if q[keep]! <= -1e9 {
                why = String(localized: "Sharpness not measured yet: keeping the first one added.")
            } else if q[keep]! - runnerUp < 0.05 {
                why = String(localized: "The photos are equally sharp and exposed: keeping the first one added.")
            } else {
                let others = pool.filter { $0 != keepRow }.compactMap { stats[ids[$0]]?.edgeRatio }.sorted()
                let mine = Self.f(stats[keep]?.edgeRatio ?? 0)
                why = others.isEmpty ? String(localized: "Keeping the sharpest and best exposed (edge sharpness \(mine)).")
                    : String(localized: "Keeping the sharpest and best exposed (edge sharpness \(mine) vs \(Self.f(others[others.count / 2])) for the others).")
            }
            var headline = String(localized: "\(rows.count) near-identical photos (visual similarity ≥ \(Self.f(smin, 3))).")
            if burst {
                let times = rows.compactMap { taken[$0] }
                let span = Int(((times.max() ?? 0) - (times.min() ?? 0)).rounded())
                headline = String(localized: "\(rows.count) near-identical photos shot \(span) s apart (burst), visual similarity ≥ \(Self.f(smin, 3)).")
            }
            let base = burst ? Self.burstCos : Self.globalCos
            let conf = 0.6 + 0.35 * min(1, max(0, smin - base + Self.linkSlack) / (1 - base + Self.linkSlack))
            return CleanupGroup(id: "near-\(ids[rows[0]])", kind: .nearDuplicate, photos: rows.map(hit), keep: keep,
                                summary: [headline, why], confidence: conf, burst: burst)
        }
    }

    // MARK: Single-photo verdicts

    private struct Verdict { let kind: CleanupKind; let row: Int; let confidence: Float; let reasons: [String] }

    private struct ZeroShot {
        var logit: [String: Float] = [:], best: [String: Int] = [:]
        var negative: Float = -.infinity, negativeName = ""
        var blurMargin: Float = 0, blurBestOK = 0
        func margin(_ k: String) -> Float { (logit[k] ?? -.infinity) - negative }
        func p(_ k: String) -> Float { 1 / (1 + exp(-(logit[k] ?? -.infinity))) }
    }

    private func zeroShot(_ row: Int, negatives: [Int]) -> ZeroShot? {
        guard let explainer, !negatives.isEmpty else { return nil }
        let v = Array(matrix[row * dim..<(row + 1) * dim])
        let cos = SearchMath.scores(matrix: prompts.matrix, rows: prompts.texts.count, dim: dim, query: v)
        var z = ZeroShot()
        var defect: Float = -.infinity, ok: Float = -.infinity
        for (i, c) in cos.enumerated() {
            let l = scale * c + bias, k = prompts.kinds[i]
            if k == "blurry.defect" { defect = max(defect, l); continue }
            if k == "blurry.ok" { if l > ok { ok = l; z.blurBestOK = i }; continue }
            if l > z.logit[k] ?? -.infinity { z.logit[k] = l; z.best[k] = i }
        }
        z.blurMargin = defect - ok
        // The concept head gives probabilities; turn them back into logits to compare like cleanup.py does.
        let p = explainer.probabilities(v)
        for i in negatives {
            let q = min(max(p[i], 1e-30), 1 - 1e-7)
            let l = log(q) - log1p(-q)
            if l > z.negative { z.negative = l; z.negativeName = explainer.concepts[i] }
        }
        return z
    }

    private func singles(ocrLength: @Sendable ([Int64]) async -> [Int64: Int]) async -> [CleanupGroup] {
        guard let explainer else { return [] }
        let negatives = explainer.concepts.indices.filter { !CleanupPrompts.overlap.contains(explainer.concepts[$0]) }
        var shots: [Int: ZeroShot] = [:]
        var needOCR: [Int64] = []
        for row in ids.indices {
            if row % 512 == 0 { await Task.yield() }
            guard let z = zeroShot(row, negatives: negatives) else { continue }
            shots[row] = z
            if let t = bestText(z), z.margin(t) > 0, z.p(t) >= Self.textP / 3 { needOCR.append(ids[row]) }
        }
        var ocr: [Int64: Int] = [:]
        if !needOCR.isEmpty { ocr = await ocrLength(needOCR) }
        var verdicts: [Verdict] = []
        for (row, z) in shots { verdicts += judge(row, z, ocr: ocr[ids[row]] ?? 0) }

        let order: [CleanupKind] = [.blurry, .screenshot, .document, .accidental]
        return order.compactMap { kind in
            let vs = verdicts.filter { $0.kind == kind }.sorted { $0.confidence > $1.confidence }
            guard !vs.isEmpty else { return nil }
            var reasons: [Int64: String] = [:]
            for v in vs { reasons[ids[v.row]] = v.reasons.joined(separator: "\n") }
            return CleanupGroup(id: kind.rawValue, kind: kind, photos: vs.map { hit($0.row) }, keep: nil,
                                summary: [Self.blurb(kind, count: vs.count)], reasons: reasons, confidence: vs[0].confidence)
        }
    }

    private static func blurb(_ kind: CleanupKind, count: Int) -> String {
        switch kind {
        case .blurry: String(localized: "\(count) photos look out of focus or shaken. Soft-focus and long-exposure shots are left out, but check before deleting.")
        case .screenshot: String(localized: "\(count) photos look like screenshots.")
        case .document: String(localized: "\(count) photos look like documents, receipts, whiteboards or slides.")
        case .accidental: String(localized: "\(count) photos look like accidental shots: pocket, floor, ceiling, a finger on the lens.")
        case .exactDuplicate, .nearDuplicate: ""
        }
    }

    private func bestText(_ z: ZeroShot) -> String? {
        CleanupPrompts.textKinds.max { z.p($0) < z.p($1) }
    }

    /// All single-photo verdicts for one photo (cleanup.py `judge`, for the kinds the apps show).
    private func judge(_ row: Int, _ z: ZeroShot, ocr: Int) -> [Verdict] {
        var out: [Verdict] = []
        let st = stats[ids[row]]

        if let st, let hit = Self.blurry(st) {
            let m = z.blurMargin
            if m >= Self.blurVeto {  // otherwise SigLIP isn't convinced it's a mistake (soft-focus art, fog): veto
                let fits = String(localized: "Looks unintentional: “\(CleanupPrompts.blurDefect[0])” fits better than “\(prompts.texts[z.blurBestOK])” (\(m >= 0 ? "+" : "")\(Self.f(m, 1)) logits).")
                out.append(Verdict(kind: .blurry, row: row, confidence: min(0.97, hit.confidence * (0.85 + 0.15 * min(1, m / 4))),
                                   reasons: hit.reasons + [fits]))
            }
        }

        // One text label per photo: a receipt is not also a document.
        if let kind = bestText(z) {
            let margin = z.margin(kind), p = z.p(kind)
            let heavy = ocr >= Self.ocrDense
            if margin > 0 && (p >= Self.textP || (heavy && p >= Self.textP / 3)) {
                let prompt = prompts.texts[z.best[kind] ?? 0]
                var reasons = [String(localized: "Best match “\(prompt)” (p = \(Self.f(p))), beats the closest ordinary subject “\(z.negativeName)” by \(Self.f(margin, 1)) logits.")]
                if heavy { reasons.append(String(localized: "Text-heavy: \(ocr) characters of recognized text.")) }
                let conf = 0.9 * Self.sigmoid(margin + 0.8 * log(p / Self.textP)) + (heavy ? 0.08 : 0)
                out.append(Verdict(kind: kind == "screenshot" ? .screenshot : .document, row: row, confidence: min(0.97, conf), reasons: reasons))
            }
        }

        if let st {
            let margin = z.margin("accidental"), p = z.p("accidental")
            let prompt = prompts.texts[z.best["accidental"] ?? 0]
            let lowDetail = Self.lowDetail(st)
            let ok = margin >= Self.accMargin && p >= 0.025 && (prompt.contains("finger") ? st.finger >= Self.finger : !lowDetail.isEmpty)
            if ok {
                var reasons = [String(localized: "Best match “\(prompt)” (p = \(Self.f(p))), beats the closest ordinary subject “\(z.negativeName)” by \(Self.f(margin, 1)) logits.")]
                reasons += lowDetail
                if st.finger >= Self.finger {
                    reasons.append(String(localized: "A soft skin-coloured blob covers \(Int((st.finger * 100).rounded()))% more of an edge than the centre (finger on the lens?)."))
                }
                let conf = 0.9 * Self.sigmoid(margin + 0.8 * log(p / 0.05))
                out.append(Verdict(kind: .accidental, row: row, confidence: min(0.97, conf), reasons: reasons))
            }
        }
        return out
    }

    private static func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }

    /// Pixel rule for blur (cleanup.py `_blurry`): (confidence, reasons) or nil.
    static func blurry(_ st: Cleanup.Stats) -> (confidence: Float, reasons: [String])? {
        guard let er = st.edgeRatio, st.edgeN >= edgeNMin else { return nil }
        let dirs = [st.edgeRatioX, st.edgeRatioY].compactMap { $0 }
        let md = dirs.min() ?? 9
        if er < blurEdgeRatio {
            return (0.6 + 0.35 * min(1, (blurEdgeRatio - er) / 0.5),
                    [String(localized: "Out of focus: even the strongest edges are soft (edge sharpness \(f(er)); in-focus photos score above 1.3).")])
        }
        if md < blurDirRatio {
            let horizontal = st.edgeRatioX == md
            let reason = horizontal
                ? String(localized: "Motion blur: edges smeared horizontally (directional sharpness \(f(md)) vs above 0.8 when steady).")
                : String(localized: "Motion blur: edges smeared vertically (directional sharpness \(f(md)) vs above 0.8 when steady).")
            return (0.55 + 0.35 * min(1, (blurDirRatio - md) / 0.4), [reason])
        }
        return nil
    }

    /// Pixel evidence that nothing was really photographed (low entropy alone isn't enough: low-key art has it).
    static func lowDetail(_ st: Cleanup.Stats) -> [String] {
        var r: [String] = []
        if st.edgeN < edgeNMin { r.append(String(localized: "Almost no edges anywhere.")) }
        if let b = blurry(st) { r += b.reasons }
        if st.lumaMean < darkMean && st.p999 < darkP999 { r.append(String(localized: "Nearly black.")) }
        return r
    }
}
