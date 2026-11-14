import Foundation

/// Many keywords per photo, for Apple Photos' own search bar (docs/photos-integration.md; numpy twin in
/// search/experiments/eval_tags.py). The vocabulary, its text embeddings and per-concept reference statistics ship as
/// resources made by ml/tag_vocab.py + ml/convert_siglip2.py --part tags.
///
/// Per photo: score every concept against the stored embedding; keep a concept when P(match) ≥ floor and its z-score
/// against the reference library ≥ zMin (drops concepts that score high on everything); keep the top k by z, plus any
/// `always` concept (people words, present on so many photos they never rank in the top k) with z ≥ alwaysZ; then
/// add each kept concept's synonyms and parents (dog → pet, animal), capped at `max` keywords.
struct Tagger: Sendable {
    struct Concept: Decodable, Sendable {
        let term: String
        let syn: [String]
        let parents: [String]
        let mean: Float
        let std: Float
    }

    struct Settings: Decodable, Sendable {
        var floor: Float
        var zMin: Float
        var k: Int
        var max: Int
        var always: [String] = []
        var alwaysZ: Float = .infinity

        enum CodingKeys: String, CodingKey { case floor, zMin = "z_min", k, max, always, alwaysZ = "always_z" }
    }

    /// Bumped by ml/tag_vocab.py whenever the vocabulary changes; the keyword writer re-diffs every photo then.
    let version: Int
    let concepts: [Concept]
    let settings: Settings
    private let matrix: [Float]  // concepts.count × dim
    private let dim: Int
    private let scale: Float, bias: Float
    private let always: [Int]

    private struct Meta: Decodable { let version: Int; let dim: Int; let select: Settings; let concepts: [Concept] }

    init(bundle: Bundle = .main, calibration: SigLIPEncoder.Calibration) throws {
        guard let metaURL = bundle.url(forResource: "siglip2_tags", withExtension: "json"),
              let vecURL = bundle.url(forResource: "siglip2_tags", withExtension: "f16")
        else { throw SigLIPEncoder.Failure.missingResource("siglip2_tags") }
        let meta = try JSONDecoder().decode(Meta.self, from: Data(contentsOf: metaURL))
        let m = SearchMath.floats(fromHalf: try Data(contentsOf: vecURL))
        guard m.count == meta.concepts.count * meta.dim else { throw SigLIPEncoder.Failure.badOutput }
        version = meta.version; concepts = meta.concepts; settings = meta.select; matrix = m; dim = meta.dim
        scale = calibration.logit_scale; bias = calibration.logit_bias
        let wanted = Set(meta.select.always)
        always = meta.concepts.indices.filter { wanted.contains(meta.concepts[$0].term) }
    }

    /// Indices of the concepts the photo clearly shows, best first.
    func direct(_ v: [Float]) -> [Int] {
        let s = SearchMath.scores(matrix: matrix, rows: concepts.count, dim: dim, query: v)
        let z = s.indices.map { (s[$0] - concepts[$0].mean) / Swift.max(concepts[$0].std, 1e-4) }
        let ranked = s.indices.map { i -> Float in
            let p = 1 / (1 + exp(-(scale * s[i] + bias)))
            return p >= settings.floor && z[i] >= settings.zMin ? z[i] : -.infinity
        }
        let top = SearchMath.topK(ranked, k: settings.k)
        let picked = Set(top)
        return top + always.filter { z[$0] >= settings.alwaysZ && !picked.contains($0) }
    }

    /// Lowercase keywords: direct terms first, then their synonyms and parents; deduplicated and capped.
    func keywords(_ v: [Float]) -> [String] {
        let kept = direct(v)
        var seen = Set<String>(), out: [String] = []
        for w in kept.map({ concepts[$0].term }) + kept.flatMap({ concepts[$0].syn + concepts[$0].parents })
        where seen.insert(w).inserted {
            out.append(w)
            if out.count == settings.max { break }
        }
        return out
    }
}
