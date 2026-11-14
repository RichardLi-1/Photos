//
//  ContentView.swift
//  Photos
//
//  Created by Richard Li on 2026-01-28.
//

import SwiftUI

/// Root: full-bleed photo grid; at the bottom, the assistant card, status pills and the floating glass search capsule
/// (or the selection bar while selecting); Select, Clean Up and Settings in the toolbar.
struct ContentView: View {
    @State private var model = AppModel()
    @State private var showSettings = false
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        NavigationStack(path: $model.path) {
            Group {
                if model.hasAccess {
                    library
                } else {
                    AccessView(model: model)
                }
            }
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { toolbar }
            .navigationDestination(for: Route.self) { route in
                switch route {
                case .photo(let id): PhotoDetailView(model: model, localID: id)
                case .cleanUp: CleanUpView(model: model)
                }
            }
        }
        .sheet(isPresented: $showSettings) { SettingsView(model: model) }
        .alert("Something Went Wrong", isPresented: Binding(get: { model.errorMessage != nil }, set: { if !$0 { model.errorMessage = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(model.errorMessage ?? "")
        }
        .sensoryFeedback(.error, trigger: model.searchFailures)
        .task {
            await model.start()
            #if DEBUG
            await SelfTest.runIfRequested()
            #endif
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { BackgroundIndexing.schedule() }
            if phase == .active { Task { await model.start() } }
        }
    }

    @ToolbarContentBuilder private var toolbar: some ToolbarContent {
        if model.isSelecting {
            ToolbarItem(placement: .topBarTrailing) {
                Button("Done") { model.endSelecting() }.bold()
            }
        } else {
            ToolbarItem(placement: .topBarTrailing) {
                Button("Select") { model.startSelecting() }
                    .disabled(!model.hasAccess || model.items.count == 0)
            }
            ToolbarItem(placement: .topBarTrailing) {
                Menu {
                    Button { model.path.append(.cleanUp) } label: { Label("Clean Up", systemImage: "sparkles") }
                    if model.isLimited {
                        Button { LimitedLibrary.presentPicker() } label: { Label("Select More Photos", systemImage: "plus.circle") }
                    }
                    Divider()
                    Button { showSettings = true } label: { Label("Settings", systemImage: "gearshape") }
                } label: {
                    Label("More", systemImage: "ellipsis.circle")
                }
                .disabled(!model.hasAccess)
            }
        }
    }

    private var library: some View {
        PhotoGrid(model: model) { model.path.append(.photo($0)) }
            .overlay {
                if model.items.count == 0 && model.query != nil && !model.isSearching {
                    ContentUnavailableView.search(text: model.searchText)
                }
            }
            .safeAreaInset(edge: .bottom, spacing: 0) {
                GlassGroup(spacing: 10) {
                    VStack(spacing: 10) {
                        if let card = model.assistant.card {
                            CommandCard(model: model, card: card)
                                .transition(.move(edge: .bottom).combined(with: .opacity))
                        }
                        StatusPills(model: model) { showSettings = true }
                        if model.isSelecting {
                            SelectionBar(model: model)
                        } else {
                            SearchCapsule(model: model)
                        }
                    }
                    .frame(maxWidth: 720)
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 8)
                .animation(reduceMotion ? nil : .smooth, value: model.status)
                .animation(reduceMotion ? nil : .smooth, value: model.assistant.card?.id)
                .animation(reduceMotion ? nil : .smooth, value: model.isSelecting)
            }
    }

    private var title: LocalizedStringKey {
        if model.isSelecting { return "Select Photos" }
        switch model.query {
        case nil: return "Library"
        case .similar: return "Similar Photos"
        case .samePlace: return "Same Place"
        default: return "Results"
        }
    }
}

#Preview {
    ContentView()
}
