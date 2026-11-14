import Foundation
import Testing
@testable import PhotosApp

/// The search field's routing and the rule planner (ios/Core/Agent, shared with the Mac app).
struct RouterTests {
    @Test func routes() {
        #expect(Router.route("dog on the beach") == .search)
        #expect(Router.route("sunset in Bali 2019") == .search)
        #expect(Router.route("when did I go to the beach?") == .question)
        #expect(Router.route("how many photos have a hot air balloon") == .question)
        #expect(Router.route("make an album of my beach photos") == .command)
        #expect(Router.route("delete these") == .command)
        #expect(Router.route("add these to Summer") == .command)
        #expect(Router.route("show my albums") == .command)       // commands win over questions
        #expect(Router.route("find duplicates") == .command)      // Clean Up, not Ask
        #expect(Router.route("show me blurry photos") == .command)
    }

    @Test func questionToSearch() {
        #expect(Router.searchText(forQuestion: "when did I go to the beach?") == "go to the beach")
        #expect(Router.searchText(forQuestion: "show me the receipts from March") == "receipts from March")
    }

    @Test func cleanQuery() {
        #expect(Router.cleanQuery("all of my beach photos") == "beach")
        #expect(Router.cleanQuery("photos of receipts") == "receipts")
        #expect(Router.cleanQuery("the hotel room") == "hotel room")
    }
}

struct RulePlannerTests {
    private let planner = RulePlanner()
    private let context = PlannerContext()

    @Test func makeAlbumWithName() async {
        let plan = await planner.plan("make an album of my beach photos called Summer", context: context)
        #expect(plan.steps == [.findPhotos(.search("beach", limit: RulePlanner.albumLimit)), .saveAlbum(name: "Summer")])
    }

    @Test func addSelectionToAlbum() async {
        let plan = await planner.plan("add these to Summer", context: context)
        #expect(plan.steps == [.findPhotos(.selection), .addToAlbum(name: "Summer")])
    }

    @Test func deleteBySearch() async {
        let plan = await planner.plan("delete blurry screenshots", context: context)
        #expect(plan.steps == [.findPhotos(.search("blurry screenshots", limit: RulePlanner.deleteLimit)), .delete])
    }

    @Test func deleteSelection() async {
        let plan = await planner.plan("delete these", context: context)
        #expect(plan.steps == [.findPhotos(.selection), .delete])
    }

    @Test func cleanUpHandOffs() async {
        #expect(await planner.plan("find duplicates", context: context).steps == [.openCleanUp(.exactDuplicate)])
        #expect(await planner.plan("clean up my library", context: context).steps == [.openCleanUp(nil)])
        #expect(await planner.plan("get rid of near duplicates", context: context).steps == [.openCleanUp(.nearDuplicate)])
    }

    @Test func albumsAndReplies() async {
        #expect(await planner.plan("show my albums", context: context).steps == [.listAlbums])
        #expect(await planner.plan("help", context: context).reply == RulePlanner.help)
        let undo = await planner.plan("undo", context: context)
        #expect(undo.steps.isEmpty && undo.reply?.contains("Recently Deleted") == true)
        #expect(await planner.plan("sing me a song", context: context).reply == RulePlanner.cant)
    }

    @Test func pronounsMeanTheSelection() {
        #expect(RulePlanner.photos("these", limit: 5) == .selection)
        #expect(RulePlanner.photos("the selected photos", limit: 5) == .selection)
        #expect(RulePlanner.photos("", limit: 5) == .selection)
        #expect(RulePlanner.photos("my dog photos", limit: 5) == .search("dog", limit: 5))
    }

    @Test func plannerFactoryAlwaysWorks() async {
        // RulePlanner without Apple Intelligence; FoundationModelsPlanner (rules first) with it. Either plans this.
        let plan = await PlannerFactory.make().plan("delete these", context: context)
        #expect(plan.steps == [.findPhotos(.selection), .delete])
    }
}

/// Our trained "same place" head, exported by ml/export_place_head.py (bundled from ios/Core/Models/).
struct PlaceHeadTests {
    @Test func matchesPyTorch() throws {
        let head = try PlaceHead(bundle: .main)
        #expect(head.inDim == SigLIPEncoder.dim)
        #expect(head.parity() >= 0.9999)
    }

    @Test func outputsUnitVectors() throws {
        let head = try PlaceHead(bundle: .main)
        var x = [Float](repeating: 0, count: head.inDim * 2)
        x[0] = 1; x[head.inDim + 5] = 1
        let z = head.embed(x, rows: 2)
        #expect(z.count == head.dim * 2)
        for r in 0..<2 {
            let row = Array(z[r * head.dim..<(r + 1) * head.dim])
            #expect(abs(SearchMath.dot(row, row) - 1) < 1e-4)
        }
    }
}

/// Clean Up's pixel rules (cleanup.py `blurry`, `low_detail`) on synthetic stats.
struct CleanupRuleTests {
    private func stats(edges: Int = 500, ratio: Float?, x: Float? = nil, y: Float? = nil) -> Cleanup.Stats {
        var s = Cleanup.Stats()
        s.edgeN = edges; s.edgeRatio = ratio; s.edgeRatioX = x; s.edgeRatioY = y
        s.lumaMean = 120; s.p999 = 250
        return s
    }

    @Test func defocus() throws {
        let b = try #require(CleanupDetector.blurry(stats(ratio: 0.6, x: 0.6, y: 0.6)))
        #expect(b.confidence > 0.6 && b.confidence <= 0.95)
    }

    @Test func sharpIsNotBlurry() {
        #expect(CleanupDetector.blurry(stats(ratio: 1.6, x: 1.5, y: 1.4)) == nil)
    }

    @Test func motionBlur() {
        #expect(CleanupDetector.blurry(stats(ratio: 1.4, x: 0.5, y: 1.3)) != nil)
    }

    @Test func tooFewEdgesToJudge() {
        #expect(CleanupDetector.blurry(stats(edges: 20, ratio: 0.5)) == nil)
        #expect(CleanupDetector.lowDetail(stats(edges: 20, ratio: nil)).count == 1)
    }

    @Test func commandKindsMapToFilters() {
        #expect(CleanupFilter(.nearDuplicate) == .duplicates)
        #expect(CleanupFilter(.receipt) == .documents)
        #expect(CleanupFilter(.meme) == .all)
        #expect(CleanupFilter(nil) == .all)
    }
}

struct PlaceNameTests {
    @Test func joinsDistinctParts() {
        #expect(PlaceResolver.join(["Paris", "Île-de-France", "France"]) == "Paris, Île-de-France, France")
        #expect(PlaceResolver.join(["Singapore", nil, "Singapore"]) == "Singapore")
        #expect(PlaceResolver.join([nil, " "]) == nil)
    }
}
