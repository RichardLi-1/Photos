package app.photosearch.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import app.photosearch.cleanup.CleanupStats

data class PhotoRow(
    val id: Long, val takenMs: Long?, val width: Int, val height: Int, val mime: String?, val bucket: String?,
    val ocr: String?,
)

/**
 * App-private index metadata (no backup: it is derived data). Plain SQLite rather than Room: one small schema, an FTS4
 * table (framework SQLite has FTS4 everywhere; FTS5 is not guaranteed), and no annotation processor in the build.
 *
 * photos.id is the MediaStore _ID. `embedded` / `ocr_done` make indexing resumable photo by photo.
 * Albums (create_album) are app-private collections: Android has no shared user-album API like iOS PhotoKit.
 * Clean Up keeps its per-photo stats (photo_stats) and near-duplicate candidates (near_pairs, a < b) here too.
 */
class PhotoDb(context: Context) : SQLiteOpenHelper(context.applicationContext, "index.db", null, 2) {

    override fun onConfigure(db: SQLiteDatabase) {
        db.enableWriteAheadLogging() // the indexer writes while the UI reads
    }

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("""CREATE TABLE photos (id INTEGER PRIMARY KEY, taken INTEGER, modified INTEGER, width INTEGER,
            height INTEGER, mime TEXT, bucket TEXT, embedded INTEGER NOT NULL DEFAULT 0, ocr TEXT,
            ocr_done INTEGER NOT NULL DEFAULT 0, failed INTEGER NOT NULL DEFAULT 0)""")
        db.execSQL("CREATE INDEX photos_taken ON photos(taken)")
        db.execSQL("CREATE VIRTUAL TABLE ocr_fts USING fts4(ocr, tokenize=unicode61)") // docid = photos.id
        db.execSQL("CREATE TABLE albums (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL COLLATE NOCASE, created INTEGER)")
        db.execSQL("""CREATE TABLE album_photos (album INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
            photo INTEGER NOT NULL, PRIMARY KEY (album, photo))""")
        createCleanup(db)
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) createCleanup(db)
    }

    private fun createCleanup(db: SQLiteDatabase) {
        db.execSQL("""CREATE TABLE IF NOT EXISTS photo_stats (id INTEGER PRIMARY KEY, hash TEXT, bytes INTEGER, w INTEGER, h INTEGER,
            lap_var REAL, lap_tile_max REAL, luma_mean REAL, p05 REAL, p999 REAL, frac_dark REAL, frac_bright REAL, frac_lit REAL,
            edge_n INTEGER, edge_ratio REAL, edge_ratio_x REAL, edge_ratio_y REAL, finger REAL, err TEXT, version INTEGER NOT NULL)""")
        db.execSQL("CREATE INDEX IF NOT EXISTS photo_stats_hash ON photo_stats(hash)")
        db.execSQL("CREATE TABLE IF NOT EXISTS near_pairs (a INTEGER NOT NULL, b INTEGER NOT NULL, s REAL NOT NULL, PRIMARY KEY (a, b))")
    }

    // ---------- sync with MediaStore ----------
    fun knownIds(): Map<Long, Long> = readableDatabase.rawQuery("SELECT id, modified FROM photos", null).use { c ->
        HashMap<Long, Long>(c.count).apply { while (c.moveToNext()) put(c.getLong(0), c.getLong(1)) }
    }

    fun upsert(rows: List<MediaPhoto>) = tx {
        for (p in rows) {
            val v = ContentValues().apply {
                put("id", p.id); put("taken", p.takenMs); put("modified", p.modified); put("width", p.width)
                put("height", p.height); put("mime", p.mime); put("bucket", p.bucket)
                put("embedded", 0); put("ocr_done", 0); put("failed", 0); putNull("ocr")
            }
            it.insertWithOnConflict("photos", null, v, SQLiteDatabase.CONFLICT_REPLACE)
            val a = arrayOf(p.id.toString())
            it.delete("ocr_fts", "docid=?", a)
            it.delete("photo_stats", "id=?", a) // changed pixels: measure again
            it.delete("near_pairs", "a=? OR b=?", arrayOf(p.id.toString(), p.id.toString()))
        }
    }

    fun delete(ids: Collection<Long>) = tx {
        for (id in ids) {
            val a = arrayOf(id.toString())
            it.delete("photos", "id=?", a); it.delete("ocr_fts", "docid=?", a); it.delete("album_photos", "photo=?", a)
            it.delete("photo_stats", "id=?", a); it.delete("near_pairs", "a=? OR b=?", arrayOf(id.toString(), id.toString()))
        }
    }

    // ---------- indexing progress ----------
    fun pendingEmbedding(limit: Int): List<Long> = ids("SELECT id FROM photos WHERE embedded=0 AND failed=0 ORDER BY taken DESC LIMIT $limit")
    fun pendingOcr(limit: Int): List<Long> = ids("SELECT id FROM photos WHERE ocr_done=0 AND failed=0 ORDER BY taken DESC LIMIT $limit")
    fun markEmbedded(ids: Collection<Long>) = tx { db -> ids.forEach { db.execSQL("UPDATE photos SET embedded=1 WHERE id=?", arrayOf(it)) } }
    fun markFailed(id: Long) = writableDatabase.execSQL("UPDATE photos SET failed=1 WHERE id=?", arrayOf(id))
    fun embeddedIds(): Set<Long> = ids("SELECT id FROM photos WHERE embedded=1").toHashSet()
    fun unembed(ids: Collection<Long>) = tx { db -> ids.forEach { db.execSQL("UPDATE photos SET embedded=0 WHERE id=?", arrayOf(it)) } }

    fun setOcr(id: Long, text: String?) = tx {
        it.execSQL("UPDATE photos SET ocr=?, ocr_done=1 WHERE id=?", arrayOf(text, id))
        it.delete("ocr_fts", "docid=?", arrayOf(id.toString()))
        if (!text.isNullOrBlank()) it.execSQL("INSERT INTO ocr_fts(docid, ocr) VALUES (?, ?)", arrayOf(id, text))
    }

    fun counts(): IndexCounts = readableDatabase.rawQuery(
        "SELECT COUNT(*), SUM(embedded), SUM(ocr_done), SUM(failed) FROM photos", null,
    ).use { c -> c.moveToFirst(); IndexCounts(c.getInt(0), c.getInt(1), c.getInt(2), c.getInt(3)) }

    // ---------- reads ----------
    fun get(id: Long): PhotoRow? = getAll(listOf(id)).firstOrNull()

    fun getAll(ids: List<Long>): List<PhotoRow> {
        if (ids.isEmpty()) return emptyList()
        val by = HashMap<Long, PhotoRow>()
        ids.chunked(500).forEach { chunk ->
            readableDatabase.rawQuery(
                "SELECT id, taken, width, height, mime, bucket, ocr FROM photos WHERE id IN (${chunk.joinToString(",")})", null,
            ).use { c ->
                while (c.moveToNext()) by[c.getLong(0)] = PhotoRow(
                    c.getLong(0), if (c.isNull(1)) null else c.getLong(1), c.getInt(2), c.getInt(3), c.getString(4), c.getString(5), c.getString(6),
                )
            }
        }
        return ids.mapNotNull { by[it] }
    }

    /** id -> capture time (ms) for every photo, for date filters. */
    fun takenTimes(): Map<Long, Long?> = readableDatabase.rawQuery("SELECT id, taken FROM photos", null).use { c ->
        HashMap<Long, Long?>(c.count).apply { while (c.moveToNext()) put(c.getLong(0), if (c.isNull(1)) null else c.getLong(1)) }
    }

    /** Photos whose OCR text contains the query's words, most words matched first (FTS4 has no bm25). */
    fun ocrSearch(query: String, limit: Int = 300): List<Long> {
        val words = Regex("\\w+").findAll(query.lowercase()).map { it.value }.filter { it.length > 2 }.distinct().toList()
        if (words.isEmpty()) return emptyList()
        val match = words.joinToString(" OR ") { if (it.length >= 4) "$it*" else it }
        return try {
            readableDatabase.rawQuery("SELECT docid, ocr FROM ocr_fts WHERE ocr_fts MATCH ? LIMIT 2000", arrayOf(match)).use { c ->
                val hits = ArrayList<Triple<Long, Int, Int>>()
                while (c.moveToNext()) {
                    val text = c.getString(1).lowercase()
                    val n = words.count { w -> Regex("\\b" + Regex.escape(w)).containsMatchIn(text) }
                    hits += Triple(c.getLong(0), n, text.length)
                }
                hits.sortedWith(compareByDescending<Triple<Long, Int, Int>> { it.second }.thenBy { it.third }).take(limit).map { it.first }
            }
        } catch (e: Exception) {
            emptyList()
        }
    }

    // ---------- albums (app-private collections) ----------
    fun findAlbum(name: String): Long? =
        readableDatabase.rawQuery("SELECT id FROM albums WHERE name=? COLLATE NOCASE", arrayOf(name)).use { if (it.moveToFirst()) it.getLong(0) else null }

    fun albumName(id: Long): String? =
        readableDatabase.rawQuery("SELECT name FROM albums WHERE id=?", arrayOf(id.toString())).use { if (it.moveToFirst()) it.getString(0) else null }

    fun createAlbum(name: String): Long =
        writableDatabase.insertOrThrow("albums", null, ContentValues().apply { put("name", name); put("created", System.currentTimeMillis()) })

    fun removeFromAlbum(album: Long, photos: Collection<Long>) = tx { db ->
        photos.forEach { db.execSQL("DELETE FROM album_photos WHERE album=? AND photo=?", arrayOf(album, it)) }
    }

    fun albumsOf(photo: Long): List<Pair<Long, String>> = readableDatabase.rawQuery(
        "SELECT a.id, a.name FROM album_photos p JOIN albums a ON a.id=p.album WHERE p.photo=?", arrayOf(photo.toString()),
    ).use { c -> buildList { while (c.moveToNext()) add(c.getLong(0) to c.getString(1)) } }

    fun addToAlbum(album: Long, photos: Collection<Long>) = tx { db ->
        photos.forEach { db.execSQL("INSERT OR IGNORE INTO album_photos(album, photo) VALUES (?, ?)", arrayOf(album, it)) }
    }

    fun albums(): List<Triple<Long, String, Int>> = readableDatabase.rawQuery(
        "SELECT a.id, a.name, COUNT(p.photo) FROM albums a LEFT JOIN album_photos p ON p.album=a.id GROUP BY a.id ORDER BY a.created DESC", null,
    ).use { c -> buildList { while (c.moveToNext()) add(Triple(c.getLong(0), c.getString(1), c.getInt(2))) } }

    fun albumCount(album: Long): Int =
        readableDatabase.rawQuery("SELECT COUNT(*) FROM album_photos WHERE album=?", arrayOf(album.toString())).use { it.moveToFirst(); it.getInt(0) }

    /** Adds photos and returns how many were not in the album yet. */
    fun addToAlbumCounting(album: Long, photos: Collection<Long>): Int {
        val before = albumCount(album)
        addToAlbum(album, photos)
        return albumCount(album) - before
    }

    fun albumPhotos(album: Long): List<Long> =
        ids("SELECT p.photo FROM album_photos p LEFT JOIN photos x ON x.id=p.photo WHERE p.album=$album ORDER BY x.taken DESC")

    // ---------- Clean Up ----------
    /** Embedded photos without current stats, oldest id first. */
    fun pendingStats(limit: Int): List<Long> = ids(
        """SELECT p.id FROM photos p LEFT JOIN photo_stats s ON s.id=p.id AND s.version=${CleanupStats.VERSION}
           WHERE p.embedded=1 AND s.id IS NULL ORDER BY p.id LIMIT $limit""",
    )

    /** Photos measured with the current stats version (failed ones included: they are not retried). */
    fun statsDone(): Set<Long> = ids("SELECT id FROM photo_stats WHERE version=${CleanupStats.VERSION}").toHashSet()

    /** (measured, embedded) for the progress line. */
    fun statsCounts(): Pair<Int, Int> = readableDatabase.rawQuery(
        """SELECT SUM(CASE WHEN s.id IS NOT NULL THEN 1 ELSE 0 END), COUNT(*) FROM photos p
           LEFT JOIN photo_stats s ON s.id=p.id AND s.version=${CleanupStats.VERSION} WHERE p.embedded=1""", null,
    ).use { c -> c.moveToFirst(); c.getInt(0) to c.getInt(1) }

    class StatsRow(val id: Long, val stats: CleanupStats?, val error: String?)

    /** One short transaction per batch: the stats and the near-duplicate candidates found with them. */
    fun saveStats(rows: List<StatsRow>, pairs: List<Triple<Long, Long, Float>>) = tx { db ->
        for (r in rows) {
            val s = r.stats
            db.insertWithOnConflict("photo_stats", null, ContentValues().apply {
                put("id", r.id); put("hash", s?.hash); put("bytes", s?.bytes); put("w", s?.width ?: 0); put("h", s?.height ?: 0)
                put("lap_var", s?.lapVar); put("lap_tile_max", s?.lapTileMax); put("luma_mean", s?.lumaMean); put("p05", s?.p05)
                put("p999", s?.p999); put("frac_dark", s?.fracDark); put("frac_bright", s?.fracBright); put("frac_lit", s?.fracLit)
                put("edge_n", s?.edgeN ?: 0); put("edge_ratio", s?.edgeRatio); put("edge_ratio_x", s?.edgeRatioX)
                put("edge_ratio_y", s?.edgeRatioY); put("finger", s?.finger); put("err", r.error); put("version", CleanupStats.VERSION)
            }, SQLiteDatabase.CONFLICT_REPLACE)
        }
        for ((a, b, s) in pairs) {
            db.execSQL("INSERT OR REPLACE INTO near_pairs(a, b, s) VALUES (?, ?, ?)", arrayOf<Any>(minOf(a, b), maxOf(a, b), s))
        }
    }

    /** Current stats of every measured photo (failed ones left out). */
    fun loadStats(): Map<Long, CleanupStats> = readableDatabase.rawQuery(
        """SELECT id, hash, bytes, w, h, lap_var, lap_tile_max, luma_mean, p05, p999, frac_dark, frac_bright, frac_lit,
           edge_n, edge_ratio, edge_ratio_x, edge_ratio_y, finger FROM photo_stats WHERE version=${CleanupStats.VERSION} AND err IS NULL""",
        null,
    ).use { c ->
        fun f(i: Int): Float? = if (c.isNull(i)) null else c.getFloat(i)
        HashMap<Long, CleanupStats>(c.count).apply {
            while (c.moveToNext()) put(c.getLong(0), CleanupStats(
                hash = c.getString(1), bytes = if (c.isNull(2)) null else c.getLong(2), width = c.getInt(3), height = c.getInt(4),
                lapVar = f(5) ?: 0f, lapTileMax = f(6) ?: 0f, lumaMean = f(7) ?: 0f, p05 = f(8) ?: 0f, p999 = f(9) ?: 255f,
                fracDark = f(10) ?: 0f, fracBright = f(11) ?: 0f, fracLit = f(12) ?: 0f, edgeN = c.getInt(13),
                edgeRatio = f(14), edgeRatioX = f(15), edgeRatioY = f(16), finger = f(17) ?: 0f,
            ))
        }
    }

    /** Near-duplicate candidates (a < b, cosine ≥ the lowest group threshold). */
    fun nearPairs(): List<Triple<Long, Long, Float>> = readableDatabase.rawQuery("SELECT a, b, s FROM near_pairs", null).use { c ->
        buildList { while (c.moveToNext()) add(Triple(c.getLong(0), c.getLong(1), c.getFloat(2))) }
    }

    /** Characters of recognized text per photo (Clean Up's "text-heavy" signal). */
    fun ocrLengths(ids: List<Long>): Map<Long, Int> = getAll(ids).associate { it.id to (it.ocr?.length ?: 0) }

    private fun ids(sql: String): List<Long> = readableDatabase.rawQuery(sql, null).use { c ->
        buildList { while (c.moveToNext()) add(c.getLong(0)) }
    }

    private inline fun <T> tx(block: (SQLiteDatabase) -> T): T {
        val db = writableDatabase
        db.beginTransaction()
        try { return block(db).also { db.setTransactionSuccessful() } } finally { db.endTransaction() }
    }
}

data class IndexCounts(val total: Int, val embedded: Int, val ocrDone: Int, val failed: Int)
