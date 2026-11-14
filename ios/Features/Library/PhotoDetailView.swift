import Photos
import SwiftUI

/// A single photo, pushed onto the navigation stack, with More Like This, Same Place and Delete.
struct PhotoDetailView: View {
    let model: AppModel
    let localID: String
    @State private var deleting = false
    @Environment(\.dismiss) private var dismiss

    private var asset: PHAsset? { PhotoLibrary.shared.assets([localID]).first }

    var body: some View {
        Group {
            if let asset {
                Thumbnail(asset: asset, contentMode: .fit, targetSide: 1600)
                    .accessibilityElement()
                    .accessibilityLabel(PhotoCell.label(for: asset))
                    .accessibilityAddTraits(.isImage)
            } else {
                ContentUnavailableView("Photo Unavailable", systemImage: "photo")
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(.systemBackground))
        .navigationTitle(asset?.creationDate?.formatted(date: .abbreviated, time: .omitted) ?? "")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .bottomBar) {
                Button {
                    model.moreLikeThis(localID)
                    model.path.removeAll()
                } label: {
                    Label("More Like This", systemImage: "square.grid.2x2")
                }
                if model.placeAvailable {
                    Spacer()
                    Button {
                        model.samePlace(localID)
                        model.path.removeAll()
                    } label: {
                        Label("Same Place", systemImage: "mappin.and.ellipse")
                    }
                }
                Spacer()
                Button(role: .destructive) {
                    deleting = true
                    Task {
                        if await model.deletePhotos([localID]) { dismiss() }
                        deleting = false
                    }
                } label: {
                    Label("Delete", systemImage: "trash")
                }
                .disabled(asset == nil || deleting)
            }
        }
    }
}
