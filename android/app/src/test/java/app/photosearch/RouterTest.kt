package app.photosearch

import app.photosearch.agent.Router
import app.photosearch.agent.Router.Route
import org.junit.Assert.assertEquals
import org.junit.Test

class RouterTest {
    private fun check(text: String, route: Route) = assertEquals("route of '$text'", route, Router.route(text))

    @Test fun searches() {
        check("dog on the beach", Route.SEARCH)
        check("beach 2019", Route.SEARCH)
        check("island sunset", Route.SEARCH) // "is" + \b: not a question
        check("doghouse", Route.SEARCH)
        check("cannes", Route.SEARCH)
        check("", Route.SEARCH)
    }

    @Test fun questions() {
        check("what did I eat in Rome", Route.QUESTION)
        check("when did I go to the beach?", Route.QUESTION)
        check("dogs?", Route.QUESTION)
        check("Show me dogs", Route.QUESTION)
        check("find my dog", Route.QUESTION)
    }

    @Test fun commandsWinOverQuestions() {
        check("make an album of my beach photos", Route.COMMAND)
        check("album: Japan", Route.COMMAND)
        check("add beach photos to Summer", Route.COMMAND)
        check("delete these", Route.COMMAND)
        check("Get rid of blurry photos", Route.COMMAND)
        check("clean up", Route.COMMAND)
        check("undo", Route.COMMAND)
        check("rename Summer to Winter", Route.COMMAND)
        check("show my albums", Route.COMMAND)
        check("albums", Route.COMMAND)
        check("show me the trash", Route.COMMAND)
        check("find duplicates", Route.COMMAND)
        check("show me blurry photos", Route.COMMAND)
        check("find near-duplicates", Route.COMMAND)
        check("photos I don't need", Route.COMMAND)
        check("what can you do?", Route.COMMAND)
    }

    @Test fun searchTextForQuestions() {
        assertEquals("go to the beach", Router.searchText("when did I go to the beach?"))
        assertEquals("dogs", Router.searchText("show me photos of dogs"))
        assertEquals("beach", Router.searchText("are there any beach photos?"))
        assertEquals("what?", Router.searchText("what?")) // nothing left: search for the question itself
    }

    @Test fun cleanQuery() {
        assertEquals("beach", Router.cleanQuery("all of my beach photos"))
        assertEquals("receipts", Router.cleanQuery("photos of receipts"))
        assertEquals("dogs", Router.cleanQuery("the dogs"))
        assertEquals("sunsets", Router.cleanQuery("“sunsets”"))
        assertEquals("blurry screenshots", Router.cleanQuery("blurry screenshots"))
    }
}
