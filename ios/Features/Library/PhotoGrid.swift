import Photos
import SwiftUI

/// Edge-to-edge square photo grid (the web prototype's "wall"). Thumbnails come from PHCachingImageManager; tapping a
/// photo opens its match card, or toggles it while selecting. Long-press for Open, More Like This, Same Place, Select.
struct PhotoGrid: View {
    @Bindable var model: AppModel
    var onOpen: (String) -> Void

    @Environment(\.dynamicTypeSize) private var typeSize

    private var columns: [GridItem] {
        // larger text → fewer, bigger tiles (still ≥ 44pt hit targets at any size)
        [GridItem(.adaptive(minimum: typeSize.isAccessibilitySize ? 160 : 110), spacing: 2)]
    }

    var body: some View {
        ScrollView {
            LazyVGrid(columns: columns, spacing: 2) {
                ForEach(0..<model.items.count, id: \.self) { i in
                    let asset = model.items[i]
                    let id = asset.localIdentifier
                    PhotoCell(asset: asset, isPicked: model.picked == id,
                              selected: model.isSelecting ? model.selection.contains(id) : nil) {
                        if model.isSelecting { model.toggleSelection(id) } else { model.picked = id }
                    }
                    .contextMenu { if !model.isSelecting { menu(id) } }
                    .popover(isPresented: Binding(get: { model.picked == id && !model.isSelecting },
                                                  set: { if !$0, model.picked == id { model.picked = nil } })) {
                        MatchCard(model: model, localID: id, onOpen: onOpen)
                            .presentationCompactAdaptation(.popover)
                    }
                }
            }
            .id(model.items.version)
        }
        .scrollDismissesKeyboard(.immediately)
    }

    @ViewBuilder private func menu(_ id: String) -> some View {
        Button { onOpen(id) } label: { Label("Open", systemImage: "arrow.up.left.and.arrow.down.right") }
        Button { model.moreLikeThis(id) } label: { Label("More Like This", systemImage: "square.grid.2x2") }
        if model.placeAvailable {
            Button { model.samePlace(id) } label: { Label("Same Place", systemImage: "mappin.and.ellipse") }
        }
        Button { model.startSelecting(id) } label: { Label("Select", systemImage: "checkmark.circle") }
        Divider()
        Button(role: .destructive) { model.delete([id]) } label: { Label("Delete", systemImage: "trash") }
    }
}

struct PhotoCell: View {
    let asset: PHAsset
    var isPicked: Bool
    var selected: Bool? = nil   // nil: not selecting
    var onTap: () -> Void

    var body: some View {
        Button(action: onTap) {
            Color(.secondarySystemBackground)
                .aspectRatio(1, contentMode: .fit)
                .overlay { Thumbnail(asset: asset) }
                .overlay { if selected == true { Color.black.opacity(0.25) } }
                .overlay(alignment: .bottomTrailing) {
                    if let selected {
                        Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                            .symbolRenderingMode(.palette)
                            .foregroundStyle(.white, selected ? Color.accentColor : Color.black.opacity(0.25))
                            .font(.title2)
                            .shadow(radius: 2)
                            .padding(6)
                    }
                }
                .clipped()
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(Self.label(for: asset))
        .accessibilityHint(selected == nil ? "Shows why this photo matched" : "")
        .accessibilityAddTraits(selected == true ? [.isImage, .isSelected] : .isImage)
    }

    static func label(for asset: PHAsset) -> Text {
        if let date = asset.creationDate {
            return Text("Photo, \(date.formatted(date: .long, time: .shortened))")
        }
        return Text("Photo")
    }
}

/// Async thumbnail (opportunistic: a fast low-res image first, then the sharp one). Never downloads from iCloud.
struct Thumbnail: View {
    let asset: PHAsset
    var contentMode: ContentMode = .fill
    var targetSide: CGFloat = 220

    @State private var image: UIImage?
    @Environment(\.displayScale) private var scale
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ZStack {
            if let image {
                Image(uiImage: image).resizable().aspectRatio(contentMode: contentMode)
                    .transition(.opacity)
            }
        }
        .animation(reduceMotion ? nil : .easeOut(duration: 0.25), value: image != nil)
        .task(id: asset.localIdentifier) {
            for await next in Self.images(for: asset, side: targetSide * scale) { image = next }
        }
    }

    static func images(for asset: PHAsset, side: CGFloat) -> AsyncStream<UIImage> {
        AsyncStream { cont in
            let options = PHImageRequestOptions()
            options.deliveryMode = .opportunistic
            options.resizeMode = .fast
            options.isNetworkAccessAllowed = false
            let manager = PhotoLibrary.shared.imageManager
            let id = manager.requestImage(for: asset, targetSize: CGSize(width: side, height: side), contentMode: .aspectFill,
                                          options: options) { image, info in
                if let image { cont.yield(image) }
                if (info?[PHImageResultIsDegradedKey] as? Bool) != true { cont.finish() }
            }
            cont.onTermination = { _ in manager.cancelImageRequest(id) }
        }
    }
}

/// Replaces the search capsule while selecting: Add to Album (or a new one), the count, Delete.
struct SelectionBar: View {
    let model: AppModel
    @State private var albums: [LibraryActions.Album] = []
    @State private var naming = false
    @State private var newName = ""

    var body: some View {
        let n = model.selection.count
        HStack(spacing: 4) {
            Menu {
                if LibraryActions.status == .authorized {
                    Button { newName = ""; naming = true } label: { Label("New Album…", systemImage: "plus") }
                    if !albums.isEmpty {
                        Section("Add to Album") {
                            ForEach(albums) { a in Button(a.name) { model.addSelection(toAlbum: a) } }
                        }
                    }
                } else {
                    Text("Albums need full access to your photos.")
                }
            } label: {
                Image(systemName: "rectangle.stack.badge.plus")
                    .font(.title3)
                    .frame(minWidth: 44, minHeight: 44)
                    .contentShape(Rectangle())
            }
            .accessibilityLabel("Add to Album")
            .disabled(n == 0)
            Spacer()
            Text(n == 0 ? String(localized: "Select Photos") : n == 1 ? String(localized: "1 Photo Selected") : String(localized: "\(n) Photos Selected"))
                .font(.headline)
                .accessibilityAddTraits(.updatesFrequently)
            Spacer()
            Button(role: .destructive) { model.delete(Array(model.selection)) } label: {
                Image(systemName: "trash")
                    .font(.title3)
                    .frame(minWidth: 44, minHeight: 44)
                    .contentShape(Rectangle())
            }
            .accessibilityLabel("Delete")
            .disabled(n == 0)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .glassBackground(in: Capsule())
        .onAppear { albums = LibraryActions.albums() }
        .alert("New Album", isPresented: $naming) {
            TextField("Name", text: $newName)
            Button("Cancel", role: .cancel) {}
            Button("Save") { model.saveSelection(asAlbum: newName) }
                .disabled(newName.trimmingCharacters(in: .whitespaces).isEmpty)
        } message: {
            Text("Adds the selected photos to a new album in Photos.")
        }
    }
}
