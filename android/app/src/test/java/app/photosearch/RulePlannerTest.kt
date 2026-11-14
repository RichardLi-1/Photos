package app.photosearch

import app.photosearch.agent.AgentPlan
import app.photosearch.agent.AgentPlan.CleanupKind
import app.photosearch.agent.AgentPlan.Photos
import app.photosearch.agent.AgentPlan.Step
import app.photosearch.agent.RulePlanner
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class RulePlannerTest {
    private val planner = RulePlanner()
    private fun plan(text: String) = planner.planNow(text)
    private fun steps(text: String, vararg steps: Step) {
        val p = plan(text)
        assertNull("'$text' should not just reply: ${p.reply}", p.reply)
        assertEquals("plan of '$text'", steps.toList(), p.steps)
    }
    private fun says(text: String, reply: String) = assertEquals("reply to '$text'", AgentPlan.say(reply), plan(text))

    private fun search(q: String, limit: Int) = Step.FindPhotos(Photos.Search(q, limit))
    private val selection = Step.FindPhotos(Photos.Selection)
    private val album = RulePlanner.ALBUM_LIMIT
    private val del = RulePlanner.DELETE_LIMIT

    @Test fun makeAlbums() {
        steps("make an album of my beach photos called Summer", search("beach", album), Step.SaveAlbum("Summer"))
        steps("Make an album of these", selection, Step.SaveAlbum("New Album"))
        steps("make a new album of my dog photos", search("dog", album), Step.SaveAlbum("Dog"))
        steps("create a beach album", search("beach", album), Step.SaveAlbum("Beach"))
        steps("album: Japan", search("Japan", album), Step.SaveAlbum("Japan"))
        steps("make an album called “Road trip” with photos of cars", search("cars", album), Step.SaveAlbum("Road trip"))
        steps("put these in a new album called Trip", selection, Step.SaveAlbum("Trip"))
    }

    @Test fun addToAlbums() {
        steps("add these to Summer", selection, Step.AddToAlbum("Summer"))
        steps("add beach photos to the album Vacation", search("beach", album), Step.AddToAlbum("Vacation"))
        steps("put the selected photos into “Family”", selection, Step.AddToAlbum("Family"))
    }

    @Test fun delete() {
        steps("delete these", selection, Step.Delete)
        steps("delete", selection, Step.Delete) // nothing named: the selection
        steps("delete blurry screenshots", search("blurry screenshots", del), Step.Delete)
        steps("remove these from my library", selection, Step.Delete)
        steps("move these to the trash", selection, Step.Delete)
        steps("trash all of the photos of receipts", search("receipts", del), Step.Delete)
    }

    @Test fun cleanUpHandOffs() {
        steps("find duplicates", Step.OpenCleanUp(CleanupKind.EXACT_DUPLICATE))
        steps("delete duplicates", Step.OpenCleanUp(CleanupKind.EXACT_DUPLICATE))
        steps("find near duplicates", Step.OpenCleanUp(CleanupKind.NEAR_DUPLICATE))
        steps("show me bursts", Step.OpenCleanUp(CleanupKind.NEAR_DUPLICATE))
        steps("clean up blurry photos", Step.OpenCleanUp(CleanupKind.BLURRY))
        steps("clean up dark photos", Step.OpenCleanUp(CleanupKind.DARK))
        steps("find screenshots", Step.OpenCleanUp(CleanupKind.SCREENSHOT))
        steps("tidy up my receipts", Step.OpenCleanUp(CleanupKind.RECEIPT))
        steps("clean up", Step.OpenCleanUp(null))
        steps("photos I don't need", Step.OpenCleanUp(null))
    }

    @Test fun findAndList() {
        steps("find dogs", search("dogs", RulePlanner.FIND_LIMIT))
        steps("show me pictures of the beach", search("beach", RulePlanner.FIND_LIMIT))
        steps("show my albums", Step.ListAlbums)
        steps("albums", Step.ListAlbums)
    }

    @Test fun replies() {
        says("help", RulePlanner.HELP)
        says("what can you do", RulePlanner.HELP)
        says("", RulePlanner.HELP)
        says("undo", RulePlanner.TRASH)
        says("Never mind.", RulePlanner.TRASH)
        says("restore my photos", RulePlanner.TRASH)
        says("empty the trash", RulePlanner.TRASH)
        says("show the trash", RulePlanner.TRASH)
        says("rename Summer to Winter", RulePlanner.ALBUM_EDIT)
        says("delete the album Summer", RulePlanner.ALBUM_EDIT)
        says("remove these from Summer", RulePlanner.ALBUM_REMOVE)
        says("open album Summer", RulePlanner.openAlbum("Summer"))
        says("sing a song", RulePlanner.CANT)
    }

    @Test fun albumRequestParsing() {
        val (name, source) = RulePlanner.albumRequest("make an album of beach photos called Summer")
        assertEquals("Summer", name)
        assertEquals("beach photos", source?.trim())
        assertEquals("Japan" to null, RulePlanner.albumRequest("album: Japan"))
        assertEquals(null to "beach", RulePlanner.albumRequest("create a beach album"))
    }
}
