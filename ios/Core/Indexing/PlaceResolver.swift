import CoreLocation
#if compiler(>=6.2)
import MapKit
#endif

/// Reverse-geocodes photo locations into place names ("Paris, Île-de-France, France").
///
/// PRIVACY: reverse geocoding sends coordinates to Apple's servers. This is the only networked feature in the app, it is
/// OFF by default and only runs after the user turns on Settings → "Look Up Place Names". Results are cached on a ~1 km
/// grid so each area is looked up once, and requests are throttled well under Apple's rate limits.
///
/// iOS 26+ (built with Xcode 26+) uses MapKit's `MKReverseGeocodingRequest`, which replaces the deprecated CLGeocoder.
actor PlaceResolver {
    static let settingKey = "placeLookupEnabled"
    private let geocoder = CLGeocoder()
    private var cache: [String: String?] = [:]

    static var isEnabled: Bool { UserDefaults.standard.bool(forKey: settingKey) }

    /// Throws when offline / rate limited (the caller retries later); `nil` means "no named place here".
    func place(lat: Double, lon: Double) async throws -> String? {
        let key = String(format: "%.2f,%.2f", lat, lon)
        if let hit = cache[key] { return hit }
        try await Task.sleep(for: .seconds(1.5))  // throttle
        let location = CLLocation(latitude: lat, longitude: lon)
        let parts: [String?]
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            parts = try await mapKitParts(location)
        } else {
            parts = try await geocoderParts(location)
        }
        #else
        parts = try await geocoderParts(location)
        #endif
        let name = Self.join(parts)
        cache[key] = name
        return name
    }

    /// "Paris", "Île-de-France", "France" → "Paris, Île-de-France, France" (repeats and blanks dropped).
    static func join(_ parts: [String?]) -> String? {
        let unique = parts.compactMap { $0?.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
            .reduce(into: [String]()) { if !$0.contains($1) { $0.append($1) } }
        return unique.isEmpty ? nil : unique.joined(separator: ", ")
    }

    private func geocoderParts(_ location: CLLocation) async throws -> [String?] {
        let marks: [CLPlacemark]
        do {
            marks = try await geocoder.reverseGeocodeLocation(location)
        } catch CLError.geocodeFoundNoResult {
            marks = []
        }
        guard let m = marks.first else { return [] }
        return [m.locality, m.administrativeArea, m.country]
    }

    #if compiler(>=6.2)
    @available(iOS 26.0, *)
    private func mapKitParts(_ location: CLLocation) async throws -> [String?] {
        guard let request = MKReverseGeocodingRequest(location: location) else { return [] }
        let items: [MKMapItem]
        do {
            items = try await request.mapItems
        } catch let error as MKError where error.code == .placemarkNotFound {
            items = []
        }
        guard let address = items.first?.addressRepresentations else { return [] }
        return [address.cityName, address.regionName]
    }
    #endif
}
