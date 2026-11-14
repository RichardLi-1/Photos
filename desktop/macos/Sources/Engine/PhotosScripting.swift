import AppKit
import Carbon.HIToolbox
import Foundation

/// Talks to Apple Photos through its scripting interface with raw Apple events (thread-safe, unlike NSAppleScript).
/// PhotoKit has no keyword API; Photos' sdef lets other apps read and write a media item's `keywords` and `spotlight`
/// (reveal) a photo. A media item's scripting id is the PHAsset localIdentifier ("UUID/L0/001").
///
/// Sandbox: `com.apple.security.scripting-targets` for com.apple.Photos (library.read, library.read-write, spotlight)
/// plus the hardened runtime's apple-events entitlement; macOS asks the user once (Privacy & Security → Automation).
enum PhotosScripting {
    static let bundleID = "com.apple.Photos"

    struct Failure: LocalizedError {
        let code: Int
        var errorDescription: String? {
            switch code {
            case Int(errAEEventNotPermitted):
                String(localized: "Photo Search isn’t allowed to control Photos. Allow it in System Settings → Privacy & Security → Automation.")
            case Int(procNotFound): String(localized: "Photos isn’t running.")
            case Int(errAETimeout): String(localized: "Photos didn’t answer in time.")
            case -1728: String(localized: "That photo isn’t in the Photos library any more.")  // errAENoSuchObject
            default: String(localized: "Photos reported error \(code).")
            }
        }
    }

    // MARK: - App

    static var isRunning: Bool { !NSRunningApplication.runningApplications(withBundleIdentifier: bundleID).isEmpty }
    static var isFrontmost: Bool { NSWorkspace.shared.frontmostApplication?.bundleIdentifier == bundleID }

    /// Starts Photos in the background if needed. Returns true if this call launched it (so the caller can quit it).
    @discardableResult
    static func launchHidden() async throws -> Bool {
        guard !isRunning else { return false }
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleID) else { throw Failure(code: Int(procNotFound)) }
        let config = NSWorkspace.OpenConfiguration()
        config.activates = false
        config.hides = true
        _ = try await NSWorkspace.shared.openApplication(at: url, configuration: config)
        for _ in 0..<60 {  // wait until it answers events (a big library takes a while to open)
            if await answers() { break }
            try await Task.sleep(for: .seconds(1))
        }
        return true
    }

    static func quit() {
        NSRunningApplication.runningApplications(withBundleIdentifier: bundleID).first?.terminate()
    }

    /// Asks macOS (and, the first time, the user) whether we may send Photos Apple events. Blocks: call off the main thread.
    static func permission(ask: Bool) -> OSStatus {
        let target = NSAppleEventDescriptor(bundleIdentifier: bundleID)
        return AEDeterminePermissionToAutomateTarget(target.aeDesc, AEEventClass(typeWildCard), AEEventID(typeWildCard), ask)
    }

    // MARK: - Media items

    static func keywords(of localIdentifier: String) throws -> [String] {
        let reply = try send(event(AEEventClass(kAECoreSuite), AEEventID(kAEGetData), direct: keywordsProperty(localIdentifier)))
        guard let value = reply.paramDescriptor(forKeyword: AEKeyword(keyDirectObject)), value.descriptorType == DescType(typeAEList) else { return [] }
        return (0..<value.numberOfItems).compactMap { value.atIndex($0 + 1)?.stringValue }  // "missing value" → []
    }

    static func setKeywords(_ keywords: [String], of localIdentifier: String) throws {
        let list = NSAppleEventDescriptor.list()
        for (i, k) in keywords.enumerated() { list.insert(NSAppleEventDescriptor(string: k), at: i + 1) }
        let e = event(AEEventClass(kAECoreSuite), AEEventID(kAESetData), direct: keywordsProperty(localIdentifier))
        e.setParam(list, forKeyword: AEKeyword(keyAEData))
        try send(e)
    }

    /// Shows the photo in Photos (the command Spotlight uses) and brings Photos to the front.
    static func reveal(_ localIdentifier: String) throws {
        try send(event(code("IPXS"), code("spot"), direct: mediaItem(localIdentifier)))
        NSRunningApplication.runningApplications(withBundleIdentifier: bundleID).first?.activate()
    }

    // MARK: - Apple events

    private static func answers() async -> Bool {
        await Task.detached { (try? send(event(AEEventClass(kCoreEventClass), AEEventID(kAEOpenApplication), direct: nil), timeout: 5)) != nil }.value
    }

    private static func code(_ s: String) -> FourCharCode { s.utf8.reduce(0) { $0 << 8 | FourCharCode($1) } }

    private static func specifier(want: DescType, form: DescType, data: NSAppleEventDescriptor,
                                  from container: NSAppleEventDescriptor) -> NSAppleEventDescriptor {
        let r = NSAppleEventDescriptor.record()
        r.setDescriptor(NSAppleEventDescriptor(typeCode: want), forKeyword: AEKeyword(keyAEDesiredClass))
        r.setDescriptor(NSAppleEventDescriptor(enumCode: form), forKeyword: AEKeyword(keyAEKeyForm))
        r.setDescriptor(data, forKeyword: AEKeyword(keyAEKeyData))
        r.setDescriptor(container, forKeyword: AEKeyword(keyAEContainer))
        return r.coerce(toDescriptorType: DescType(typeObjectSpecifier)) ?? r
    }

    /// `media item id "<localIdentifier>"`
    private static func mediaItem(_ localIdentifier: String) -> NSAppleEventDescriptor {
        specifier(want: code("IPmi"), form: DescType(formUniqueID), data: NSAppleEventDescriptor(string: localIdentifier),
                  from: .null())
    }

    /// `keywords of media item id "<localIdentifier>"`
    private static func keywordsProperty(_ localIdentifier: String) -> NSAppleEventDescriptor {
        specifier(want: DescType(cProperty), form: DescType(formPropertyID), data: NSAppleEventDescriptor(typeCode: code("IPkw")),
                  from: mediaItem(localIdentifier))
    }

    private static func event(_ eventClass: AEEventClass, _ id: AEEventID, direct: NSAppleEventDescriptor?) -> NSAppleEventDescriptor {
        let e = NSAppleEventDescriptor(eventClass: eventClass, eventID: id, targetDescriptor: NSAppleEventDescriptor(bundleIdentifier: bundleID),
                                       returnID: AEReturnID(kAutoGenerateReturnID), transactionID: AETransactionID(kAnyTransactionID))
        if let direct { e.setParam(direct, forKeyword: AEKeyword(keyDirectObject)) }
        return e
    }

    @discardableResult
    private static func send(_ e: NSAppleEventDescriptor, timeout: TimeInterval = 60) throws -> NSAppleEventDescriptor {
        let reply: NSAppleEventDescriptor
        do { reply = try e.sendEvent(options: [.waitForReply, .neverInteract], timeout: timeout) }
        catch let error as NSError { throw Failure(code: error.code) }
        if let err = reply.paramDescriptor(forKeyword: AEKeyword(keyErrorNumber))?.int32Value, err != 0 { throw Failure(code: Int(err)) }
        return reply
    }
}
