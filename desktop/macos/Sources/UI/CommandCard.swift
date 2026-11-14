import SwiftUI

/// The Ask / command card at the top of the results (docs/mac-app.md "Ask and commands"). A command that changes the
/// library shows what it will do, with thumbnails, and runs only on Confirm. Confirm has no keyboard shortcut on
/// purpose: Return in the search field must never confirm a delete.
struct CommandCard: View {
    let model: AppModel
    let card: AssistantCard

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            switch card.content {
            case .ask(let question, let searched):
                header(question, systemImage: "questionmark.bubble")
                Text("Answering questions needs macOS 27 with Apple Intelligence. Until then, here are the photos that match “\(searched)”.")
                    .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if !model.hits.isEmpty { PhotoStrip(model: model, photos: Array(model.hits.prefix(8)), total: model.hits.count) }
            case .working(let text):
                HStack(spacing: 8) { ProgressView().controlSize(.small); Text(text).foregroundStyle(.secondary) }
            case .message(let text):
                header(text, systemImage: "text.bubble", bold: false)
            case .cleanUp(let kind):
                cleanUp(kind)
            case .preview(let preview):
                header(preview.title, systemImage: preview.isDelete ? "trash" : "rectangle.stack.badge.plus", closable: false)
                Text(preview.detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                PhotoStrip(model: model, photos: Array(preview.photos.prefix(24)), total: preview.photos.count)
                HStack {
                    Spacer()
                    Button("Cancel") { model.cancelCommand() }
                    Button(preview.isDelete ? String(localized: "Delete") : String(localized: "Confirm"),
                           role: preview.isDelete ? .destructive : nil) { model.confirmCommand() }
                        .buttonStyle(.borderedProminent)
                        .tint(preview.isDelete ? Color.red : Color.accentColor)
                }
                .controlSize(.large)
            case .running(let preview):
                HStack(spacing: 8) { ProgressView().controlSize(.small); Text(preview.title).font(.callout.weight(.semibold)) }
            case .done(let text):
                header(text, systemImage: "checkmark.circle.fill", bold: false)
            case .failed(let text):
                header(text, systemImage: "exclamationmark.triangle", bold: false)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassBackground(in: RoundedRectangle(cornerRadius: 14), prominent: true)
        .accessibilityElement(children: .contain)
    }

    private func header(_ text: String, systemImage: String, bold: Bool = true, closable: Bool = true) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: systemImage).foregroundStyle(.secondary)
            Text(text).font(bold ? Font.callout.weight(.semibold) : Font.callout).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            if closable {
                Button { model.cancelCommand() } label: { Image(systemName: "xmark") }
                    .buttonStyle(.borderless).help("Dismiss").accessibilityLabel("Dismiss")
            }
        }
    }

    @ViewBuilder private func cleanUp(_ kind: AgentPlan.CleanupKind?) -> some View {
        let what = kind?.label ?? String(localized: "duplicates, blurry photos, screenshots and accidental shots")
        header(String(localized: "Clean Up finds \(what) and keeps the best photo of each group."), systemImage: "sparkles", bold: false)
        if let open = model.assistant.openCleanUp {
            HStack {
                Spacer()
                Button("Open Clean Up") { open(kind); model.cancelCommand() }.buttonStyle(.borderedProminent)
            }
        } else {
            Text("Clean Up isn’t in this version of Photo Search yet.").font(.callout).foregroundStyle(.secondary)
        }
    }
}

/// A row of small thumbnails; clicking one opens its match card.
private struct PhotoStrip: View {
    let model: AppModel
    let photos: [SearchHit]
    let total: Int

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 4) {
                ForEach(photos) { hit in
                    Thumbnail(localID: hit.localID, maxSide: 160)
                        .frame(width: 56, height: 56)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                        .contentShape(Rectangle())
                        .onTapGesture { model.selection = hit.id }
                        .accessibilityElement()
                        .accessibilityLabel(PhotoRef(localID: hit.localID)?.displayName ?? "")
                        .accessibilityAddTraits([.isImage, .isButton])
                }
                if total > photos.count {
                    Text("+\(total - photos.count)").font(.callout.monospacedDigit()).foregroundStyle(.secondary).padding(.horizontal, 8)
                }
            }
        }
    }
}
