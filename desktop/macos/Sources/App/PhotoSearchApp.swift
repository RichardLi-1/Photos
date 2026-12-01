import AppKit
import SwiftUI

/// Entry point: `--self-test …` runs the headless end-to-end check (see SelfTest.swift) and exits; otherwise the app.
@main
enum Main {
    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        if args.first == "--self-test" {
            let done = DispatchSemaphore(value: 0)
            nonisolated(unsafe) var code: Int32 = 1
            Task.detached {
                code = await SelfTest.run(Array(args.dropFirst()))
                done.signal()
            }
            done.wait()
            exit(code)
        }
        PhotoSearchApp.main()
    }
}

struct PhotoSearchApp: App {
    @State private var model = AppModel()

    var body: some Scene {
        WindowGroup("Photo Search") {
            ContentView(model: model)
                .frame(minWidth: 760, minHeight: 480)
        }
        .commands {
            CommandGroup(replacing: .appInfo) {
                Button("About Photo Search") { AboutPanel.show() }
            }
            CommandGroup(after: .newItem) {
                Button("Add Folder…") { model.chooseFolder() }.keyboardShortcut("o")
                Button("Set Up Photos Library…") { model.openPhotosSetup() }
            }
            CommandGroup(replacing: .help) {
                Button("Photo Search Help") { Links.open(Links.help) }
                Button("Privacy") { Links.open(Links.privacy) }
                Divider()
                Button("Acknowledgements") { Links.openAcknowledgements() }
                Button("Get the Latest Version…") { Links.open(Links.releases) }
            }
        }

        Settings {
            SettingsView(model: model)
        }
    }
}

/// The standard About panel. The credits are drawn in the system label color, so they stay readable in Dark Mode.
enum AboutPanel {
    @MainActor static func show() {
        let style = NSMutableParagraphStyle()
        style.alignment = .center
        let text = String(localized: """
            Search your photos by describing them. Everything runs on this Mac: no network access, no account, no analytics.

            SigLIP2 by Google (Apache 2.0). Keywords from Open Images (CC BY 4.0), Places365 and WordNet 3.0. \
            Help → Acknowledgements has the full notices.
            """)
        let credits = NSAttributedString(string: text, attributes: [
            .font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize),
            .foregroundColor: NSColor.labelColor,
            .paragraphStyle: style,
        ])
        NSApp.orderFrontStandardAboutPanel(options: [.credits: credits])
    }
}

/// Help menu destinations. They open in the browser, so the app itself still never makes a connection; there is no
/// update check for the same reason, only a link to the releases page.
enum Links {
    static let help = URL(string: "https://github.com/RichardLi-1/Photos/blob/main/desktop/README.md")!
    static let privacy = URL(string: "https://github.com/RichardLi-1/Photos/blob/main/docs/privacy.md")!
    static let releases = URL(string: "https://github.com/RichardLi-1/Photos/releases/latest")!

    @MainActor static func open(_ url: URL) { NSWorkspace.shared.open(url) }

    /// The bundled license notices (Resources/Acknowledgements.txt), in the default text editor.
    @MainActor static func openAcknowledgements() {
        guard let url = Bundle.main.url(forResource: "Acknowledgements", withExtension: "txt") else { return }
        NSWorkspace.shared.open(url)
    }
}
