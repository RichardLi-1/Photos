import SwiftUI

/// Settings → Ask → "Use Private Cloud Compute for harder questions" (docs/mac-app.md "Ask and commands"). On by default.
enum PrivateCloudSetting {
    static let key = "usePrivateCloudCompute"

    /// Ask needs Foundation Models (macOS 27 with Apple Intelligence). This build's SDK (macOS 15.5) can't link it, so
    /// Ask is never available here; with a newer SDK, check `SystemLanguageModel.default.isAvailable` behind #available.
    static var askSupported: Bool { false }

    /// The stored value, defaulting to on (`@AppStorage`'s default isn't written to UserDefaults).
    static var enabled: Bool { UserDefaults.standard.object(forKey: key) as? Bool ?? true }
}

/// The Settings window (⌘,): where photos come from, Photos keywords, and Ask (docs/mac-app.md "Settings window").
struct SettingsView: View {
    let model: AppModel

    var body: some View {
        TabView {
            SourcesSettings(model: model)
                .tabItem { Label("Sources", systemImage: "folder") }
            PhotosSettings(model: model)
                .tabItem { Label("Photos", systemImage: "photo.stack") }
            AskSettings()
                .tabItem { Label("Ask", systemImage: "sparkles") }
        }
        .frame(width: 520, height: 420)
    }
}

/// Folders and the Photos library. The sidebar still lists folders for browsing; adding and removing happens here too.
private struct SourcesSettings: View {
    let model: AppModel

    var body: some View {
        Form {
            Section {
                if model.folders.isEmpty {
                    Text("No folders yet.").foregroundStyle(.secondary)
                }
                ForEach(model.folders) { f in
                    HStack {
                        Label {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(f.url.lastPathComponent).lineLimit(1)
                                Text(f.available ? f.url.path : String(localized: "Not available right now: \(f.url.path)"))
                                    .font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                            }
                        } icon: { Image(systemName: f.available ? "folder" : "externaldrive.badge.xmark") }
                        Spacer()
                        Button { model.removeFolder(f) } label: { Image(systemName: "minus.circle") }
                            .buttonStyle(.borderless)
                            .help("Remove from Photo Search")
                            .accessibilityLabel("Remove \(f.url.lastPathComponent)")
                    }
                }
                Button("Add Folder…") { model.chooseFolder() }
            } header: {
                Text("Folders")
            } footer: {
                Text("Photo Search only reads these folders. Nothing is moved, changed or uploaded, and folder photos can’t be deleted or put in albums.")
                    .font(.caption).foregroundStyle(.secondary)
            }

            Section {
                Toggle("Include Photos library", isOn: Binding(get: { model.includePhotos },
                                                               set: { on in Task { await model.setIncludePhotos(on) } }))
            } header: {
                Text("Photos Library")
            } footer: {
                Text("Only photos stored on this Mac are read; iCloud originals are never downloaded. Albums and deletes change the Photos library, always after you confirm.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
    }
}

/// Keywords written to Photos (docs/photos-integration.md "Protecting the user's library").
private struct PhotosSettings: View {
    let model: AppModel
    @State private var confirmRemove = false

    var body: some View {
        Form {
            PhotosPermissionsSection(model: model)
            if !model.keywordsAvailable {
                Section {
                    Text("Keywords aren’t available: this build doesn’t include the tag vocabulary, or the index isn’t ready yet.")
                        .foregroundStyle(.secondary)
                }
            } else {
                Section {
                    Toggle("Add keywords to Photos", isOn: Binding(get: { model.keywordsEnabled },
                                                                    set: { on in Task { await model.setKeywordsEnabled(on) } }))
                        .disabled(!model.includePhotos)
                    Text("Adds words like “beach” or “birthday cake” to each photo’s keywords so Photos’ own search finds them. Keywords sync through iCloud Photos and are end-to-end encrypted only with Advanced Data Protection.")
                        .font(.caption).foregroundStyle(.secondary)
                    if !model.includePhotos {
                        Label("Turn on the Photos library in Sources first.", systemImage: "info.circle")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }

                Section("Status") {
                    let s = model.keywordStatus
                    LabeledContent("Tagged") {
                        Text(s.tagged == 1 ? String(localized: "1 photo") : String(localized: "\(s.tagged.formatted()) photos"))
                            .monospacedDigit()
                    }
                    LabeledContent("State") {
                        HStack(spacing: 6) {
                            if s.state == .running || s.state == .removing { ProgressView().controlSize(.small) }
                            Text(stateText(s)).foregroundStyle(stateIsFailure(s) ? Color.red : Color.secondary)
                        }
                    }
                    Button("Remove All Keywords…", role: .destructive) { confirmRemove = true }
                        .disabled(s.state == .removing)
                        .help("Removes only the keywords Photo Search added")
                }
            }
        }
        .formStyle(.grouped)
        .confirmationDialog("Remove all keywords Photo Search added?", isPresented: $confirmRemove, titleVisibility: .visible) {
            Button("Remove All Keywords", role: .destructive) { Task { await model.removeAllKeywords() } }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Only keywords Photo Search added are removed. Your own keywords, titles and captions are left alone. Adding keywords is turned off.")
        }
    }

    private func stateText(_ s: PhotosKeywords.Status) -> String {
        switch s.state {
        case .idle: model.keywordsEnabled ? String(localized: "Up to date") : String(localized: "Off")
        case .running: s.pending > 0 ? String(localized: "Adding keywords · \(s.pending.formatted()) photos to go")
                                     : String(localized: "Adding keywords…")
        case .waiting(let why): why
        case .removing: String(localized: "Removing keywords…")
        case .failed(let why): String(localized: "Stopped: \(why)")
        }
    }

    private func stateIsFailure(_ s: PhotosKeywords.Status) -> Bool {
        if case .failed = s.state { true } else { false }
    }
}

/// Both permissions Photos features need, read live, each with its fix (the setup sheet walks through the same two).
private struct PhotosPermissionsSection: View {
    let model: AppModel
    @State private var library = PhotosPermissions.library
    @State private var automation: PhotosPermissions.Automation = .unknown
    @State private var asking = false

    var body: some View {
        Section {
            LabeledContent("Photos library") {
                switch library {
                case .allowed:
                    Text(model.includePhotos ? "Allowed" : "Allowed · turned off in Sources").foregroundStyle(.secondary)
                case .notAsked:
                    Button("Allow…") { Task { await model.enablePhotosLibrary(); library = PhotosPermissions.library } }
                case .denied:
                    Button("Open Privacy & Security") { PhotosPermissions.openLibrarySettings() }
                }
            }
            LabeledContent("Control Photos") {
                switch automation {
                case .allowed:
                    Text("Allowed").foregroundStyle(.secondary)
                case .denied:
                    Button("Open Privacy & Security") { PhotosPermissions.openAutomationSettings() }
                case .notAsked, .unknown:
                    if asking {
                        ProgressView().controlSize(.small)
                    } else {
                        Button("Allow…") {
                            Task {
                                asking = true
                                let a = await PhotosPermissions.requestAutomation()
                                if a != .unknown { automation = a }
                                asking = false
                            }
                        }
                    }
                }
            }
        } header: {
            Text("Permissions")
        } footer: {
            Text("Controlling Photos is what Show in Photos and keywords use. Both can be changed in System Settings → Privacy & Security.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .task { await refresh() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            Task { await refresh() }
        }
    }

    private func refresh() async {
        library = PhotosPermissions.library
        let a = await PhotosPermissions.automation()
        if a != .unknown { automation = a }  // unknown only means Photos isn't running
    }
}

/// Ask and commands use Foundation Models; Private Cloud Compute answers what the on-device model can't.
private struct AskSettings: View {
    @AppStorage(PrivateCloudSetting.key) private var usePrivateCloud = true

    var body: some View {
        Form {
            Section {
                Toggle("Use Private Cloud Compute for harder questions", isOn: $usePrivateCloud)
                    .disabled(!PrivateCloudSetting.askSupported)
                Text("Ask plans every question on this Mac. With this on, questions the on-device model can’t answer go to Apple Private Cloud Compute, which processes them without storing them. With it off, Ask answers from on-device results only.")
                    .font(.caption).foregroundStyle(.secondary)
                if !PrivateCloudSetting.askSupported {
                    Label("Ask needs macOS 27 with Apple Intelligence. On this Mac the search field only searches.", systemImage: "info.circle")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
    }
}
