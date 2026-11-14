import Foundation
import Photos

/// Changes to the Photos library, through PhotoKit only (docs/mac-app.md "Changing photos"). Shared by the Mac and iOS
/// apps. On the Mac, folder photos are read-only: callers pass PHAsset localIdentifiers (`PhotoRef.asset`), never files.
///
/// Deleting goes through `PHAssetChangeRequest.deleteAssets`: the system shows its own confirmation and the photos go to
/// Recently Deleted for 30 days. Albums are real Photos albums.
enum LibraryActions {
    static let maxDelete = 500, maxAlbumBatch = 2000

    struct Failure: LocalizedError { let errorDescription: String?; init(_ m: String) { errorDescription = m } }

    /// The PHAsset ids among `localIDs` (index keys); folder photos are dropped. On iOS every index key is an asset id.
    static func assetIDs(_ localIDs: [String]) -> [String] {
        #if os(macOS)
        localIDs.compactMap { if case .asset(let id)? = PhotoRef(localID: $0) { id } else { nil } }
        #else
        localIDs
        #endif
    }

    static var status: PHAuthorizationStatus { PHPhotoLibrary.authorizationStatus(for: .readWrite) }

    struct Album: Identifiable, Hashable, Sendable { let id: String; let name: String; let count: Int }

    static func albums() -> [Album] {
        guard status == .authorized || status == .limited else { return [] }
        var out: [Album] = []
        PHAssetCollection.fetchAssetCollections(with: .album, subtype: .albumRegular, options: nil).enumerateObjects { c, _, _ in
            guard c.canPerform(.addContent) else { return }
            out.append(Album(id: c.localIdentifier, name: c.localizedTitle ?? "", count: c.estimatedAssetCount == NSNotFound ? 0 : c.estimatedAssetCount))
        }
        return out.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    /// An existing album for a loosely typed name: exact, then prefix, then substring, ignoring case.
    static func findAlbum(_ name: String, in albums: [Album]) -> Album? {
        let n = name.trimmingCharacters(in: .whitespacesAndNewlines.union(.init(charactersIn: "\"'“”"))).lowercased()
        guard !n.isEmpty else { return nil }
        return albums.first { $0.name.lowercased() == n } ?? albums.first { $0.name.lowercased().hasPrefix(n) }
            ?? albums.first { $0.name.lowercased().contains(n) }
    }

    /// Creates an album named `name` (or reuses an existing one with that exact name) and adds the photos.
    /// Returns the album and how many photos were newly added.
    @discardableResult
    static func saveAlbum(named name: String, assetIDs ids: [String]) async throws -> (album: Album, added: Int) {
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty, name.count <= 100 else { throw Failure(String(localized: "Album names are 1–100 characters.")) }
        try requireAccess(full: true)
        let options = PHFetchOptions()
        options.predicate = NSPredicate(format: "localizedTitle == %@", name)
        var collection = PHAssetCollection.fetchAssetCollections(with: .album, subtype: .albumRegular, options: options).firstObject
        if collection == nil {
            var placeholder: PHObjectPlaceholder?
            try await PHPhotoLibrary.shared().performChanges {
                placeholder = PHAssetCollectionChangeRequest.creationRequestForAssetCollection(withTitle: name).placeholderForCreatedAssetCollection
            }
            collection = placeholder.flatMap { PHAssetCollection.fetchAssetCollections(withLocalIdentifiers: [$0.localIdentifier], options: nil).firstObject }
        }
        guard let collection else { throw Failure(String(localized: "Couldn’t create the album.")) }
        let added = try await add(ids, to: collection)
        return (Album(id: collection.localIdentifier, name: name, count: PHAsset.fetchAssets(in: collection, options: nil).count), added)
    }

    static func add(_ ids: [String], toAlbum albumID: String) async throws -> Int {
        guard let c = PHAssetCollection.fetchAssetCollections(withLocalIdentifiers: [albumID], options: nil).firstObject else {
            throw Failure(String(localized: "That album no longer exists."))
        }
        return try await add(ids, to: c)
    }

    /// Moves photos to Recently Deleted. The system asks the user to confirm; cancelling throws.
    static func delete(assetIDs ids: [String]) async throws -> Int {
        let ids = Array(Set(ids))
        guard !ids.isEmpty else { return 0 }
        guard ids.count <= maxDelete else { throw Failure(String(localized: "At most \(maxDelete) photos at a time.")) }
        try requireAccess()
        let assets = PHAsset.fetchAssets(withLocalIdentifiers: ids, options: nil)
        guard assets.count > 0 else { return 0 }
        try await PHPhotoLibrary.shared().performChanges { PHAssetChangeRequest.deleteAssets(assets) }
        return assets.count
    }

    // MARK: - Helpers

    private static func add(_ ids: [String], to collection: PHAssetCollection) async throws -> Int {
        guard collection.canPerform(.addContent) else { throw Failure(String(localized: "That album can’t be changed.")) }
        guard ids.count <= maxAlbumBatch else { throw Failure(String(localized: "At most \(maxAlbumBatch) photos at a time.")) }
        try requireAccess(full: true)
        var present = Set<String>()
        PHAsset.fetchAssets(in: collection, options: nil).enumerateObjects { a, _, _ in present.insert(a.localIdentifier) }
        let assets = PHAsset.fetchAssets(withLocalIdentifiers: ids.filter { !present.contains($0) }, options: nil)
        guard assets.count > 0 else { return 0 }
        try await PHPhotoLibrary.shared().performChanges { PHAssetCollectionChangeRequest(for: collection)?.addAssets(assets) }
        return assets.count
    }

    /// The Mac always needs full access. On iOS, deleting also works on a limited selection (the photos the user shared);
    /// albums need full access.
    private static func requireAccess(full: Bool = false) throws {
        #if os(macOS)
        guard status == .authorized else {
            throw Failure(String(localized: "Photo Search needs full access to Photos for this. Allow it in System Settings → Privacy & Security → Photos."))
        }
        #else
        guard status == .authorized || (!full && status == .limited) else {
            throw Failure(String(localized: "This needs full access to your photos. Allow it in Settings → Apps → Photo Search → Photos."))
        }
        #endif
    }
}
