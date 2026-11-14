import Photos
import SwiftUI

/// The Ask / command card above the search field (the iOS twin of the Mac's CommandCard). A command that changes the
/// library shows what it will do, with thumbnails, and runs only on Confirm. The keyboard's Search key never confirms.
struct CommandCard: View {
    let model: AppModel
    let card: AssistantCard

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            switch card.content {
            case .ask(let question, let searched, let answer, let evidence, let answering):
                header(question, systemImage: "questionmark.bubble")
                if answering {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text("Looking through your photos…").foregroundStyle(.secondary)
                    }
                } else if let answer {
                    Text(answer).fixedSize(horizontal: false, vertical: true)
                    Label("Answered on this device from the photos below.", systemImage: "lock")
                        .font(.caption).foregroundStyle(.secondary)
                } else if Answerer.isAvailable {
                    Text("Couldn’t answer that from your photos. These match “\(searched)”.")
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                } else {
                    Text("Answers need Apple Intelligence (iOS 26 or later). Until then, these are the photos that match “\(searched)”.")
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                if !evidence.isEmpty { PhotoStrip(model: model, ids: evidence, total: evidence.count, numbered: answer != nil) }
            case .working(let text):
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(text).foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
            case .message(let text):
                header(text, systemImage: "text.bubble", bold: false)
            case .cleanUp(let kind):
                let what = kind?.label ?? String(localized: "duplicates, blurry photos, screenshots and accidental shots")
                header(String(localized: "Clean Up finds \(what) and keeps the best photo of each group."), systemImage: "sparkles", bold: false)
                HStack {
                    Spacer()
                    Button("Open Clean Up") { model.openCleanUp(kind) }
                        .prominentActionStyle()
                }
            case .preview(let preview):
                header(preview.title, systemImage: preview.isDelete ? "trash" : "rectangle.stack.badge.plus", closable: false)
                Text(preview.detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                PhotoStrip(model: model, ids: Array(preview.photos.prefix(24)), total: preview.photos.count)
                ViewThatFits(in: .horizontal) {
                    HStack { Spacer(); buttons(preview) }
                    VStack(alignment: .trailing, spacing: 8) { buttons(preview) }.frame(maxWidth: .infinity, alignment: .trailing)
                }
            case .running(let preview):
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(preview.title).font(.callout.weight(.semibold))
                }
                .accessibilityElement(children: .combine)
            case .done(let text):
                header(text, systemImage: "checkmark.circle.fill", bold: false)
            case .failed(let text):
                header(text, systemImage: "exclamationmark.triangle", bold: false)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassBackground(in: RoundedRectangle(cornerRadius: 22, style: .continuous), prominent: true, interactive: false)
        .accessibilityElement(children: .contain)
    }

    @ViewBuilder private func buttons(_ preview: CommandPreview) -> some View {
        Button("Cancel") { model.cancelCommand() }
            .buttonStyle(.bordered)
            .frame(minHeight: 44)
        Button(preview.isDelete ? String(localized: "Delete") : String(localized: "Confirm"),
               role: preview.isDelete ? .destructive : nil) { model.confirmCommand() }
            .prominentActionStyle(tint: preview.isDelete ? .red : .accentColor)
            .frame(minHeight: 44)
    }

    private func header(_ text: String, systemImage: String, bold: Bool = true, closable: Bool = true) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: systemImage).foregroundStyle(.secondary).accessibilityHidden(true)
            Text(text).font(bold ? Font.callout.weight(.semibold) : Font.callout).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            if closable {
                Button { model.cancelCommand() } label: {
                    Image(systemName: "xmark").font(.footnote.weight(.semibold))
                        .frame(minWidth: 44, minHeight: 44).contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .accessibilityLabel("Dismiss")
            }
        }
        .accessibilityElement(children: .contain)
    }
}

/// A row of small thumbnails; tapping one opens the photo.
private struct PhotoStrip: View {
    let model: AppModel
    let ids: [String]
    let total: Int
    var numbered = false

    var body: some View {
        let assets = PhotoLibrary.shared.assets(ids)
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 4) {
                ForEach(Array(assets.enumerated()), id: \.element.localIdentifier) { i, asset in
                    Button { model.path.append(.photo(asset.localIdentifier)) } label: {
                        Color.clear
                            .frame(width: 56, height: 56)
                            .overlay { Thumbnail(asset: asset, targetSide: 120) }
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                            .overlay(alignment: .topLeading) {
                                if numbered {
                                    Text("\(i + 1)").font(.caption2.weight(.bold)).monospacedDigit()
                                        .padding(.horizontal, 5).padding(.vertical, 1)
                                        .background(Capsule().fill(.black.opacity(0.55)))
                                        .foregroundStyle(.white).padding(3)
                                }
                            }
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(numbered ? Text("Photo \(i + 1), ") + PhotoCell.label(for: asset) : PhotoCell.label(for: asset))
                    .accessibilityAddTraits(.isImage)
                }
                if total > assets.count {
                    Text("+\(total - assets.count)").font(.callout.monospacedDigit()).foregroundStyle(.secondary).padding(.horizontal, 8)
                }
            }
        }
    }
}
