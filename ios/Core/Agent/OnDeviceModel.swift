import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Apple's on-device language model (Foundation Models, iOS / macOS 26+ with Apple Intelligence) behind two small
/// seams, so the apps build and work without it:
/// - `PlannerFactory.make()`: commands. RulePlanner first (deterministic, tested); the model only plans what the rules
///   don't understand. Either way the plan goes through the same preview + Confirm executor.
/// - `Answerer`: questions. It answers from what the index already knows about the top matches (date, place, text in
///   the photo, concepts), never from pixels, and only on the device: no Private Cloud Compute, no network.
///
/// Built with Xcode 16 (no FoundationModels SDK), everything here compiles to the rule-based fallbacks.
enum PlannerFactory {
    static func make() -> any Planner {
        #if canImport(FoundationModels)
        if #available(iOS 26.0, macOS 26.0, *), OnDeviceModel.isAvailable { return FoundationModelsPlanner() }
        #endif
        return RulePlanner()
    }
}

enum OnDeviceModel {
    /// True when the SDK, the OS, the device and the user's Apple Intelligence setting all allow the on-device model.
    static var isAvailable: Bool {
        #if canImport(FoundationModels)
        if #available(iOS 26.0, macOS 26.0, *) {
            if case .available = SystemLanguageModel.default.availability { return true }
        }
        #endif
        return false
    }
}

/// What the index knows about one photo a question's search found (numbered from 1, as shown on the card).
struct AnswerEvidence: Sendable {
    let number: Int
    let date: Date?
    let place: String?
    let text: String?        // OCR: words written in the photo
    let concepts: [String]   // the photo's top concepts ("beach", "sunset")

    var line: String {
        var parts = ["Photo \(number)"]
        if let date { parts.append("taken " + date.formatted(.iso8601.year().month().day())) }
        if let place, !place.isEmpty { parts.append("at " + place) }
        if !concepts.isEmpty { parts.append("shows " + concepts.joined(separator: ", ")) }
        if let text, !text.isEmpty { parts.append("text in photo: \"" + String(text.prefix(160)) + "\"") }
        return parts.joined(separator: "; ")
    }
}

enum Answerer {
    static var isAvailable: Bool { OnDeviceModel.isAvailable }

    /// A one- or two-sentence answer grounded in `evidence`, or nil (no model, or it failed / refused).
    static func answer(_ question: String, evidence: [AnswerEvidence]) async -> String? {
        #if canImport(FoundationModels)
        if #available(iOS 26.0, macOS 26.0, *), isAvailable, !evidence.isEmpty {
            let session = LanguageModelSession(instructions: """
                You answer questions about the user's own photo library. You are given the best search matches for the \
                question, one line per photo, with the date, place, what the photo shows and any text written in it. \
                Answer in one or two short sentences using only these lines. Refer to photos by number, like "Photo 2". \
                If the lines don't answer the question, say what the closest photos show instead. Never invent dates, \
                places or counts.
                """)
            let prompt = "Question: \(question)\n\nMatches:\n" + evidence.map(\.line).joined(separator: "\n")
            do {
                let reply = try await session.respond(to: prompt).content
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                return reply.isEmpty ? nil : reply
            } catch {
                return nil
            }
        }
        #endif
        return nil
    }
}

#if canImport(FoundationModels)
/// The model fills this in for a command RulePlanner didn't understand; `FoundationModelsPlanner` turns it into an
/// `AgentPlan` with the same limits RulePlanner uses.
@available(iOS 26.0, macOS 26.0, *)
@Generable
struct CommandDraft {
    @Guide(description: "The one action the user asked for. Use unsupported for anything else, such as editing, sharing or renaming.")
    var action: CommandAction
    @Guide(description: "Which photos: \"selection\" when the user means photos already selected or shown (these, this, them, selected); otherwise a short visual search phrase such as \"beach at sunset\" or \"receipts from 2023\". Empty when no photos are involved.")
    var photos: String
    @Guide(description: "The album name for makeAlbum or addToAlbum; otherwise empty.")
    var album: String
    @Guide(description: "For cleanUp only, one of: exactDuplicate, nearDuplicate, blurry, overexposed, dark, screenshot, receipt, document, whiteboard, meme, accidental. Empty means everything.")
    var cleanupKind: String
}

@available(iOS 26.0, macOS 26.0, *)
@Generable
enum CommandAction {
    case find, makeAlbum, addToAlbum, delete, listAlbums, cleanUp, help, unsupported
}

@available(iOS 26.0, macOS 26.0, *)
struct FoundationModelsPlanner: Planner {
    private let rules = RulePlanner()

    func plan(_ text: String, context: PlannerContext) async -> AgentPlan {
        let ruled = await rules.plan(text, context: context)
        guard ruled.steps.isEmpty, ruled.reply == RulePlanner.cant else { return ruled }  // the rules understood it

        let session = LanguageModelSession(instructions: """
            You turn one request about the user's photo library into a single action. Available actions: find photos, \
            make an album, add photos to an album, delete photos (they go to Recently Deleted), list albums, open Clean Up \
            (duplicates, blurry photos, screenshots and similar), or help. Pick unsupported for anything else.
            """)
        var prompt = "Request: \(text)"
        if context.selectionCount > 0 { prompt += "\nThe user has \(context.selectionCount) photos selected." }
        if !context.albumNames.isEmpty { prompt += "\nExisting albums: " + context.albumNames.prefix(40).joined(separator: ", ") }
        guard let draft = try? await session.respond(to: prompt, generating: CommandDraft.self).content else { return ruled }

        let phrase = draft.photos.lowercased() == "selection" ? "" : draft.photos
        let album = draft.album.trimmingCharacters(in: .whitespacesAndNewlines.union(.init(charactersIn: "\"'“”")))
        switch draft.action {
        case .find:
            let q = Router.cleanQuery(phrase)
            return q.isEmpty ? ruled : AgentPlan(steps: [.findPhotos(.search(q, limit: RulePlanner.findLimit))])
        case .makeAlbum:
            let photos = RulePlanner.photos(phrase, limit: RulePlanner.albumLimit)
            let name = album.isEmpty ? (phrase.isEmpty ? String(localized: "New Album") : phrase.prefix(1).uppercased() + phrase.dropFirst()) : album
            return AgentPlan(steps: [.findPhotos(photos), .saveAlbum(name: String(name.prefix(100)))])
        case .addToAlbum:
            guard !album.isEmpty else { return ruled }
            return AgentPlan(steps: [.findPhotos(RulePlanner.photos(phrase, limit: RulePlanner.albumLimit)), .addToAlbum(name: album)])
        case .delete:
            return AgentPlan(steps: [.findPhotos(RulePlanner.photos(phrase, limit: RulePlanner.deleteLimit)), .delete])
        case .listAlbums:
            return AgentPlan(steps: [.listAlbums])
        case .cleanUp:
            return AgentPlan(steps: [.openCleanUp(AgentPlan.CleanupKind(rawValue: draft.cleanupKind))])
        case .help:
            return .say(RulePlanner.help)
        case .unsupported:
            return ruled
        }
    }
}
#endif
