package app.photosearch.cleanup

import app.photosearch.search.Sessions
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.roundToLong
import kotlin.math.sqrt

/**
 * Photos you may not need: a port of ios/Core/Cleanup/Cleanup.swift (itself search/photosearch/cleanup.py). Nothing
 * here deletes anything. Signals, all on this device:
 * - per-photo stats (SHA-1 of the original bytes, Laplacian + edge-width sharpness, luminance, a "finger on the lens"
 *   blob) from a 384 px decode, computed by [StatsWorker] after indexing and kept in the index database;
 * - the stored SigLIP vectors: cosine for near-duplicates and bursts (candidate pairs found by the same worker);
 *   zero-shot prompts against ordinary subjects (the bundled "why it matched" concepts) for screenshots, documents and
 *   accidental shots; and the "defect vs on purpose" veto that keeps soft-focus art out of Blurry.
 */
enum class CleanupKind {
    EXACT_DUPLICATE, NEAR_DUPLICATE, BLURRY, SCREENSHOT, DOCUMENT, ACCIDENTAL;

    /** Look-alikes where one photo is kept, vs photos flagged one by one. */
    val isLookAlike get() = this == EXACT_DUPLICATE || this == NEAR_DUPLICATE
}

/** One Clean Up group. Every group explains itself: [summary] for the group, [reasons] per photo. */
data class CleanupGroup(
    val id: String,
    val kind: CleanupKind,
    val photos: List<Long>,
    val keep: Long?,                         // the pre-selected photo to keep (look-alikes only)
    val summary: List<String>,
    val reasons: Map<Long, String> = emptyMap(),
    val confidence: Float,
    val burst: Boolean = false,
)

/** Per-photo pixel stats (cleanup.py `photo_stats`, the columns the rules use). */
data class CleanupStats(
    val hash: String? = null,
    val bytes: Long? = null,
    val width: Int = 0,
    val height: Int = 0,
    val lapVar: Float = 0f,
    val lapTileMax: Float = 0f,
    val lumaMean: Float = 0f,
    val p05: Float = 0f,
    val p999: Float = 0f,
    val fracDark: Float = 0f,
    val fracBright: Float = 0f,
    val fracLit: Float = 0f,
    val edgeN: Int = 0,
    val edgeRatio: Float? = null,
    val edgeRatioX: Float? = null,
    val edgeRatioY: Float? = null,
    val finger: Float = 0f,
) {
    companion object {
        const val VERSION = 1 // bump when the stats change: older rows are recomputed
        const val SIDE = 384  // every photo is measured at this long side so sharpness numbers compare
    }
}

/** cleanup.py PROMPTS / CONTRAST (the kinds the apps show), embedded once per process with the text encoder. */
class CleanupPrompts(val texts: List<String>, val kinds: List<String>, val matrix: FloatArray) {
    companion object {
        val POSITIVE: List<Pair<String, List<String>>> = listOf(
            "screenshot" to listOf("a screenshot of a phone screen", "a screenshot of a computer screen", "a screenshot of a website",
                "a screenshot of a text message conversation", "a screenshot of an app user interface"),
            "receipt" to listOf("a photo of a receipt", "a printed shopping receipt with prices", "a restaurant bill", "an invoice"),
            "document" to listOf("a photo of a document", "a scanned page of text", "a photo of a printed page of text",
                "a paper form filled in", "a photo of a typed letter"),
            "whiteboard" to listOf("a photo of a whiteboard", "a whiteboard with handwritten notes", "a classroom blackboard covered in notes",
                "a photo of a presentation slide on a projector screen"),
            "accidental" to listOf("an accidental photo taken inside a pocket", "an accidental blurry photo of the floor",
                "an accidental photo of the ceiling", "a finger covering the camera lens",
                "a photo taken by mistake showing nothing", "a completely black photo", "a motion blurred accidental photo"),
        )
        val TEXT_KINDS = listOf("screenshot", "receipt", "document", "whiteboard")
        /** Quality defect: the defect wording must beat the "done on purpose" wording (the veto on the pixel stats). */
        val BLUR_DEFECT = listOf("a blurry out of focus photo", "a photo ruined by camera shake", "a shaky blurry snapshot")
        val BLUR_ON_PURPOSE = listOf("a sharp photo", "a photo of fog", "a minimalist photo of the sky", "a long exposure photo",
            "a photo with a sharp subject and a softly blurred background", "an artistic soft focus photo")
        /** Ordinary-subject competitors = the bundled concepts minus those that overlap a category on purpose. */
        val OVERLAP = setOf("document", "receipt", "newspaper", "notebook", "book", "menu", "sign with text", "poster",
            "map", "laptop", "phone", "black and white photo", "dark moody photo")

        /** Every prompt with its kind, in the order [build] expects the embeddings. */
        fun all(): List<Pair<String, String>> =
            POSITIVE.flatMap { (kind, list) -> list.map { it to kind } } +
                BLUR_DEFECT.map { it to "blurry.defect" } + BLUR_ON_PURPOSE.map { it to "blurry.ok" }

        fun build(embed: (String) -> FloatArray): CleanupPrompts {
            val all = all()
            val vecs = all.map { embed(it.first) }
            val dim = vecs.firstOrNull()?.size ?: 0
            val m = FloatArray(all.size * dim)
            vecs.forEachIndexed { i, v -> v.copyInto(m, i * dim) }
            return CleanupPrompts(all.map { it.first }, all.map { it.second }, m)
        }
    }
}

/**
 * cleanup.py `pixel_stats` on an sRGB render of the ≤384 px decode (luma as PIL's "L": 0.299 R + 0.587 G + 0.114 B).
 * Pure: ARGB_8888 ints in, so it runs in JVM unit tests.
 */
object PixelStats {
    /** [px] is the ≤384 px image; [small] the same image at ≤96 px for the finger blob (null: no finger check). */
    fun measure(px: IntArray, w: Int, h: Int, small: IntArray? = null, sw: Int = 0, sh: Int = 0): CleanupStats? {
        if (w < 8 || h < 8) return null
        val n = w * h
        val g = FloatArray(n)
        val hist = IntArray(256)
        var sum = 0.0
        for (i in 0 until n) {
            val c = px[i]
            val v = minOf(255f, Math.round(0.299f * ((c shr 16) and 0xff) + 0.587f * ((c shr 8) and 0xff) + 0.114f * (c and 0xff)).toFloat())
            g[i] = v
            hist[v.toInt()]++
            sum += v
        }
        val lumaMean = (sum / n).toFloat()
        val p05 = percentile(hist, n, 5.0)
        val p999 = percentile(hist, n, 99.9)
        val fracDark = (0 until 20).sumOf { hist[it] }.toFloat() / n
        val fracBright = (246..255).sumOf { hist[it] }.toFloat() / n
        val fracLit = (129..255).sumOf { hist[it] }.toFloat() / n

        // Laplacian: global variance, best of a 4×4 grid of tiles, and |L| (zero on the border) for edge sharpness
        val hl = h - 2
        val wl = w - 2
        val rowTile = bands(hl, 4)
        val colTile = bands(wl, 4)
        val tileSum = DoubleArray(16); val tileSq = DoubleArray(16); val tileN = DoubleArray(16)
        var lsum = 0.0; var lsq = 0.0
        val alap = FloatArray(n)
        for (y in 1 until h - 1) {
            for (x in 1 until w - 1) {
                val i = y * w + x
                val l = 4 * g[i] - g[i - w] - g[i + w] - g[i - 1] - g[i + 1]
                alap[i] = abs(l)
                val d = l.toDouble()
                lsum += d; lsq += d * d
                val t = rowTile[y - 1] * 4 + colTile[x - 1]
                tileSum[t] += d; tileSq[t] += d * d; tileN[t] += 1.0
            }
        }
        val lapN = (hl * wl).toDouble()
        val lapVar = (lsq / lapN - (lsum / lapN) * (lsum / lapN)).toFloat()
        var tileMax = 0.0
        for (t in 0 until 16) {
            if (tileN[t] <= 0) continue
            val m = tileSum[t] / tileN[t]
            tileMax = maxOf(tileMax, tileSq[t] / tileN[t] - m * m)
        }

        // Edge width: |2nd derivative| / |1st derivative| at the strongest edges (contrast-independent)
        val gx = FloatArray(n); val gy = FloatArray(n); val mag = FloatArray(n); val dxx = FloatArray(n); val dyy = FloatArray(n)
        for (y in 0 until h) {
            for (x in 1 until w - 1) {
                val i = y * w + x
                gx[i] = (g[i + 1] - g[i - 1]) / 2
                dxx[i] = abs(g[i + 1] - 2 * g[i] + g[i - 1])
            }
        }
        for (y in 1 until h - 1) {
            for (x in 0 until w) {
                val i = y * w + x
                gy[i] = (g[i + w] - g[i - w]) / 2
                dyy[i] = abs(g[i + w] - 2 * g[i] + g[i - w])
            }
        }
        for (i in 0 until n) mag[i] = sqrt(gx[i] * gx[i] + gy[i] * gy[i])
        val both = edgeRatio(mag, max3(max3(alap, w, h, alongX = false), w, h, alongX = true))
        val ratioX = edgeRatio(gx, max3(dxx, w, h, alongX = true)).first // motion blur smears one direction only
        val ratioY = edgeRatio(gy, max3(dyy, w, h, alongX = false)).first

        return CleanupStats(
            lapVar = lapVar, lapTileMax = tileMax.toFloat(), lumaMean = lumaMean, p05 = p05, p999 = p999,
            fracDark = fracDark, fracBright = fracBright, fracLit = fracLit,
            edgeN = both.second, edgeRatio = both.first, edgeRatioX = ratioX, edgeRatioY = ratioY,
            finger = if (small != null && sw >= 2 && sh >= 2) finger(small, sw, sh) else 0f,
        )
    }

    /** numpy-style linear-interpolated percentile of 8-bit values from their histogram. */
    fun percentile(hist: IntArray, n: Int, q: Double): Float {
        val pos = q / 100 * (n - 1)
        val lo = pos.toInt()
        fun value(k: Int): Int {
            var c = 0
            for (v in hist.indices) { c += hist[v]; if (c > k) return v }
            return 255
        }
        val a = value(lo)
        val b = value(minOf(n - 1, lo + 1))
        return (a + (pos - lo) * (b - a)).toFloat()
    }

    /** Band index (0 until parts) of each of [length] positions, splitting like numpy's `i * length // parts`. */
    fun bands(length: Int, parts: Int): IntArray {
        val out = IntArray(maxOf(length, 0)) { parts - 1 }
        for (p in 0 until parts) for (i in (p * length / parts) until ((p + 1) * length / parts)) out[i] = p
        return out
    }

    /** Max over each pixel and its two neighbours along one axis. */
    fun max3(a: FloatArray, w: Int, h: Int, alongX: Boolean): FloatArray {
        val out = a.copyOf()
        val step = if (alongX) 1 else w
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                val hasPrev = if (alongX) x > 0 else y > 0
                val hasNext = if (alongX) x < w - 1 else y < h - 1
                if (hasPrev) out[i] = maxOf(out[i], a[i - step])
                if (hasNext) out[i] = maxOf(out[i], a[i + step])
            }
        }
        return out
    }

    /**
     * cleanup.py `_edge_ratio`: a step edge blurred with width s scores ~1/s, so in-focus photos land around 1.7–3 and
     * blurred ones below 0.8. (ratio, strong-edge count); ratio is null with fewer than 20 strong edges.
     */
    fun edgeRatio(d1: FloatArray, d2: FloatArray): Pair<Float?, Int> {
        val a = FloatArray(d1.size) { abs(d1[it]) }
        val sorted = a.copyOf().also { it.sort() }
        val pos = 0.99 * (sorted.size - 1)
        val lo = pos.toInt()
        val hi = minOf(lo + 1, sorted.size - 1)
        val p99 = sorted[lo] + (pos - lo).toFloat() * (sorted[hi] - sorted[lo])
        val threshold = maxOf(p99, 8f)
        var n = 0
        var s1 = 0.0
        var s2 = 0.0
        for (i in a.indices) if (a[i] >= threshold) { n++; s1 += a[i]; s2 += d2[i] }
        if (n < 20) return null to n
        return ((s2 / n) / (s1 / n + 1e-6)).toFloat() to n
    }

    /**
     * cleanup.py `_finger`: share of an edge cell (3×3 grid) covered by a smooth, warm, skin-like blob, minus the same
     * share in the centre. A finger over the lens is a soft orange/red/brown blob creeping in from a border.
     */
    fun finger(px: IntArray, w: Int, h: Int): Float {
        val n = w * h
        val luma = FloatArray(n)
        val warm = BooleanArray(n)
        for (i in 0 until n) {
            val c = px[i]
            val r = ((c shr 16) and 0xff).toFloat(); val g = ((c shr 8) and 0xff).toFloat(); val b = (c and 0xff).toFloat()
            warm[i] = r > 60 && r > g + 12 && g >= b - 5 && r - b > 35
            luma[i] = 0.299f * r + 0.587f * g + 0.114f * b
        }
        val rowCell = bands(h, 3)
        val colCell = bands(w, 3)
        val hits = DoubleArray(9)
        val counts = DoubleArray(9)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                val dx = when (x) { 0 -> luma[i + 1] - luma[i]; w - 1 -> luma[i] - luma[i - 1]; else -> (luma[i + 1] - luma[i - 1]) / 2 }
                val dy = when (y) { 0 -> luma[i + w] - luma[i]; h - 1 -> luma[i] - luma[i - w]; else -> (luma[i + w] - luma[i - w]) / 2 }
                val cell = rowCell[y] * 3 + colCell[x]
                counts[cell] += 1.0
                if (warm[i] && sqrt(dx * dx + dy * dy) < 6) hits[cell] += 1.0
            }
        }
        val share = DoubleArray(9) { if (counts[it] > 0) hits[it] / counts[it] else 0.0 }
        val edge = (0 until 9).filter { it != 4 }.maxOf { share[it] }
        return (edge - share[4]).toFloat()
    }
}

/**
 * cleanup.py `Detector`: all candidates in one pass. Thresholds are cleanup.py's `T` (calibrated on synthetic
 * degradations of library photos and checked on contact sheets; see search/NOTES.md).
 *
 * [ids] are in ascending order (MediaStore ids grow as photos are added, so the first is "the first one added").
 * [vector] returns row r's unit SigLIP vector. [pairs] are candidate (row a, row b, cosine) with cosine ≥ 0.95, from
 * the stats pass; when null every pair is compared here (fine for tests and small libraries).
 * [conceptP] is the "why it matched" concept head's probabilities for a vector, [concepts] its names.
 */
class CleanupDetector(
    private val ids: LongArray,
    private val vector: (Int) -> FloatArray,
    private val stats: Map<Long, CleanupStats>,
    private val taken: List<Long?>,
    private val prompts: CleanupPrompts?,
    private val concepts: List<String>,
    private val conceptP: ((FloatArray) -> FloatArray)?,
    private val scale: Float,
    private val bias: Float,
    private val pairs: List<Triple<Int, Int, Float>>? = null,
) {
    companion object {
        const val BURST_COS = 0.95f       // same session, shot within BURST_WINDOW_MS
        const val BURST_WINDOW_MS = 120_000L
        const val GLOBAL_COS = 0.978f     // different sessions or no timestamps: stricter
        const val LINK_SLACK = 0.02f      // every pair inside a group must be within this of the group's threshold
        const val EDGE_N_MIN = 100        // need real edges before judging focus
        const val BLUR_EDGE_RATIO = 1.0f  // defocus: in-focus photos ≥ 1.3, 1.5 px blur ≤ 0.7
        const val BLUR_DIR_RATIO = 0.7f   // motion blur along one axis
        const val BLUR_VETO = 1.0f        // logits by which the defect wording must win
        const val DARK_MEAN = 30f
        const val DARK_P999 = 50f
        const val ACC_MARGIN = 1.0f       // accidental prompt must beat every ordinary subject by this much
        const val TEXT_P = 0.05f          // text kinds: calibrated probability needed (a third with dense OCR text)
        const val OCR_DENSE = 80          // characters of OCR text that count as "text-heavy"
        const val FINGER = 0.5f
        val CANDIDATE_COS = minOf(BURST_COS, GLOBAL_COS)

        fun f(x: Float, digits: Int = 2) = "%.${digits}f".format(x)
        private fun sigmoid(x: Float) = 1f / (1f + exp(-x))

        /** Pixel rule for blur (cleanup.py `_blurry`): (confidence, reasons) or null. */
        fun blurry(st: CleanupStats): Pair<Float, List<String>>? {
            val er = st.edgeRatio ?: return null
            if (st.edgeN < EDGE_N_MIN) return null
            val md = listOfNotNull(st.edgeRatioX, st.edgeRatioY).minOrNull() ?: 9f
            if (er < BLUR_EDGE_RATIO) {
                return (0.6f + 0.35f * minOf(1f, (BLUR_EDGE_RATIO - er) / 0.5f)) to
                    listOf("Out of focus: even the strongest edges are soft (edge sharpness ${f(er)}; in-focus photos score above 1.3).")
            }
            if (md < BLUR_DIR_RATIO) {
                val reason = if (st.edgeRatioX == md) {
                    "Motion blur: edges smeared horizontally (directional sharpness ${f(md)} vs above 0.8 when steady)."
                } else {
                    "Motion blur: edges smeared vertically (directional sharpness ${f(md)} vs above 0.8 when steady)."
                }
                return (0.55f + 0.35f * minOf(1f, (BLUR_DIR_RATIO - md) / 0.4f)) to listOf(reason)
            }
            return null
        }

        /** Pixel evidence that nothing was really photographed (low entropy alone isn't enough: low-key art has it). */
        fun lowDetail(st: CleanupStats): List<String> {
            val r = ArrayList<String>()
            if (st.edgeN < EDGE_N_MIN) r += "Almost no edges anywhere."
            blurry(st)?.let { r += it.second }
            if (st.lumaMean < DARK_MEAN && st.p999 < DARK_P999) r += "Nearly black."
            return r
        }

        private fun blurb(kind: CleanupKind, count: Int): String = when (kind) {
            CleanupKind.BLURRY -> "$count photos look out of focus or shaken. Soft-focus and long-exposure shots are left out, but check before deleting."
            CleanupKind.SCREENSHOT -> "$count photos look like screenshots."
            CleanupKind.DOCUMENT -> "$count photos look like documents, receipts, whiteboards or slides."
            CleanupKind.ACCIDENTAL -> "$count photos look like accidental shots: pocket, floor, ceiling, a finger on the lens."
            CleanupKind.EXACT_DUPLICATE, CleanupKind.NEAR_DUPLICATE -> ""
        }
    }

    /** Exact duplicates, near-duplicates/bursts, then blurry, screenshots, documents and accidental shots. */
    suspend fun detect(ocrLength: suspend (List<Long>) -> Map<Long, Int>): List<CleanupGroup> {
        if (ids.isEmpty()) return emptyList()
        val (exact, copies) = exactDuplicates()
        val out = ArrayList<CleanupGroup>()
        out += exact.sortedByDescending { it.photos.size }
        out += nearDuplicates(copies).sortedByDescending { it.confidence }
        out += singles(ocrLength)
        return out
    }

    /** Which photo of a group to keep: in focus, well exposed, large (cleanup.py `quality`). */
    fun quality(id: Long): Float {
        val s = stats[id] ?: return -1e9f
        var q = ln1p(s.lapTileMax) + 0.5f * ln1p(s.lapVar) + minOf(s.edgeRatio ?: 0f, 3f)
        q -= 3 * maxOf(0f, s.fracDark - 0.25f) + 3 * maxOf(0f, s.fracBright - 0.10f)
        q += 0.15f * ln(maxOf(1, s.width * s.height).toFloat())
        return q
    }

    // ---------------------------------------------------------------- exact duplicates

    /** Identical bytes. Every Android photo is in the one MediaStore library, so the first one added is kept. */
    private fun exactDuplicates(): Pair<List<CleanupGroup>, Set<Int>> {
        val byHash = LinkedHashMap<String, MutableList<Int>>()
        for (row in ids.indices) stats[ids[row]]?.hash?.let { byHash.getOrPut(it) { ArrayList() } += row }
        val groups = ArrayList<CleanupGroup>()
        val copies = HashSet<Int>()
        for ((hash, rows) in byHash) {
            if (rows.size < 2) continue
            val keep = rows[0]
            copies += rows.filter { it != keep }
            groups += CleanupGroup(
                id = "exact-$hash", kind = CleanupKind.EXACT_DUPLICATE, photos = rows.map { ids[it] }, keep = ids[keep],
                summary = listOf("${rows.size} files with identical contents.", "Keeping the first one added."), confidence = 0.99f,
            )
        }
        return groups to copies
    }

    // ---------------------------------------------------------------- near-duplicates and bursts

    private class Link(val s: Float, val a: Int, val b: Int, val burst: Boolean)

    private fun nearDuplicates(copies: Set<Int>): List<CleanupGroup> {
        val session = Sessions.assign(taken)
        fun isBurst(a: Int, b: Int): Boolean {
            if (session[a] < 0 || session[a] != session[b]) return false
            val ta = taken[a] ?: return false
            val tb = taken[b] ?: return false
            return abs(ta - tb) <= BURST_WINDOW_MS
        }
        val cache = HashMap<Int, FloatArray>()
        fun vec(r: Int) = cache.getOrPut(r) { vector(r) }
        fun dot(a: Int, b: Int): Float {
            val x = vec(a); val y = vec(b)
            var s = 0f
            for (i in x.indices) s += x[i] * y[i]
            return s
        }

        val links = ArrayList<Link>()
        for ((p, q, s) in pairs ?: allPairs(::dot)) {
            val i = minOf(p, q); val j = maxOf(p, q)
            if (i == j || i in copies || j in copies || s < CANDIDATE_COS) continue
            val burst = isBurst(i, j)
            if (s >= (if (burst) BURST_COS else GLOBAL_COS)) links += Link(s, i, j, burst)
        }

        // Complete-ish linkage: strongest pairs first; two groups merge only if every cross pair is similar enough, so
        // A~B, B~C never drags in an unrelated C (union-find chained 17 textures into one group in the prototype).
        links.sortByDescending { it.s }
        val groupOf = HashMap<Int, Int>()
        val members = HashMap<Int, List<Int>>()
        val burstOf = HashMap<Int, Boolean>()
        for (p in links) {
            val ga = groupOf[p.a] ?: p.a
            val gb = groupOf[p.b] ?: p.b
            if (ga == gb) continue
            val a = members[ga] ?: listOf(p.a)
            val b = members[gb] ?: listOf(p.b)
            val need = (if (p.burst) BURST_COS else GLOBAL_COS) - LINK_SLACK
            if (a.size * b.size > 1 && a.any { x -> b.any { dot(x, it) < need } }) continue
            val g = if (members[ga] != null) ga else if (members[gb] != null) gb else ga
            val merged = a + b
            for (m in merged) groupOf[m] = g
            val burst = (burstOf[ga] ?: true) && (burstOf[gb] ?: true) && p.burst
            members.remove(ga); members.remove(gb)
            members[g] = merged
            burstOf[g] = burst
        }

        return members.map { (g, unsorted) ->
            val rows = unsorted.sortedBy { ids[it] }
            var smin = 1f
            for (x in rows.indices) for (y in x + 1 until rows.size) smin = minOf(smin, dot(rows[x], rows[y]))
            val burst = burstOf[g] ?: false
            val q = rows.associate { ids[it] to quality(ids[it]) }
            val keepRow = rows.maxWith(compareBy<Int> { q.getValue(ids[it]) }.thenByDescending { ids[it] })
            val keep = ids[keepRow]
            val runnerUp = rows.filter { it != keepRow }.maxOfOrNull { q.getValue(ids[it]) } ?: -1e9f
            val why = when {
                q.getValue(keep) <= -1e9f -> "Sharpness not measured yet: keeping the first one added."
                q.getValue(keep) - runnerUp < 0.05f -> "The photos are equally sharp and exposed: keeping the first one added."
                else -> {
                    val others = rows.filter { it != keepRow }.mapNotNull { stats[ids[it]]?.edgeRatio }.sorted()
                    val mine = f(stats[keep]?.edgeRatio ?: 0f)
                    if (others.isEmpty()) "Keeping the sharpest and best exposed (edge sharpness $mine)."
                    else "Keeping the sharpest and best exposed (edge sharpness $mine vs ${f(others[others.size / 2])} for the others)."
                }
            }
            var headline = "${rows.size} near-identical photos (visual similarity ≥ ${f(smin, 3)})."
            if (burst) {
                val times = rows.mapNotNull { taken[it] }
                val span = (((times.maxOrNull() ?: 0L) - (times.minOrNull() ?: 0L)) / 1000.0).roundToLong()
                headline = "${rows.size} near-identical photos shot $span s apart (burst), visual similarity ≥ ${f(smin, 3)}."
            }
            val base = if (burst) BURST_COS else GLOBAL_COS
            val conf = 0.6f + 0.35f * minOf(1f, maxOf(0f, smin - base + LINK_SLACK) / (1 - base + LINK_SLACK))
            CleanupGroup(
                id = "near-${ids[rows[0]]}", kind = CleanupKind.NEAR_DUPLICATE, photos = rows.map { ids[it] }, keep = keep,
                summary = listOf(headline, why), confidence = conf, burst = burst,
            )
        }
    }

    /** Every pair with cosine ≥ [CANDIDATE_COS] (O(n²): the app gets its pairs from the stats pass instead). */
    private fun allPairs(dot: (Int, Int) -> Float): List<Triple<Int, Int, Float>> {
        val out = ArrayList<Triple<Int, Int, Float>>()
        for (i in ids.indices) for (j in i + 1 until ids.size) {
            val s = dot(i, j)
            if (s >= CANDIDATE_COS) out += Triple(i, j, s)
        }
        return out
    }

    // ---------------------------------------------------------------- single-photo verdicts

    private class Verdict(val kind: CleanupKind, val row: Int, val confidence: Float, val reasons: List<String>)

    private class ZeroShot {
        val logit = HashMap<String, Float>()
        val best = HashMap<String, Int>()
        var negative = Float.NEGATIVE_INFINITY
        var negativeName = ""
        var blurMargin = 0f
        var blurBestOK = 0
        fun margin(k: String) = (logit[k] ?: Float.NEGATIVE_INFINITY) - negative
        fun p(k: String) = 1f / (1f + exp(-(logit[k] ?: Float.NEGATIVE_INFINITY)))
    }

    private fun zeroShot(row: Int, negatives: List<Int>): ZeroShot? {
        val pr = prompts ?: return null
        val cp = conceptP ?: return null
        if (negatives.isEmpty() || pr.texts.isEmpty()) return null
        val v = vector(row)
        val dim = v.size
        val z = ZeroShot()
        var defect = Float.NEGATIVE_INFINITY
        var ok = Float.NEGATIVE_INFINITY
        for (i in pr.texts.indices) {
            var c = 0f
            val o = i * dim
            for (j in 0 until dim) c += pr.matrix[o + j] * v[j]
            val l = scale * c + bias
            val k = pr.kinds[i]
            if (k == "blurry.defect") { defect = maxOf(defect, l); continue }
            if (k == "blurry.ok") { if (l > ok) { ok = l; z.blurBestOK = i }; continue }
            if (l > (z.logit[k] ?: Float.NEGATIVE_INFINITY)) { z.logit[k] = l; z.best[k] = i }
        }
        z.blurMargin = defect - ok
        // The concept head gives probabilities; turn them back into logits to compare like cleanup.py does.
        val p = cp(v)
        for (i in negatives) {
            val q = p[i].coerceIn(1e-30f, 1 - 1e-7f)
            val l = ln(q) - ln1p(-q)
            if (l > z.negative) { z.negative = l; z.negativeName = concepts[i] }
        }
        return z
    }

    private suspend fun singles(ocrLength: suspend (List<Long>) -> Map<Long, Int>): List<CleanupGroup> {
        if (prompts == null || conceptP == null) return emptyList()
        val negatives = concepts.indices.filter { concepts[it] !in CleanupPrompts.OVERLAP }
        val shots = arrayOfNulls<ZeroShot>(ids.size)
        val needOcr = ArrayList<Long>()
        for (row in ids.indices) {
            if (row % 512 == 0) kotlinx.coroutines.yield()
            val z = zeroShot(row, negatives) ?: continue
            shots[row] = z
            val t = bestText(z)
            if (z.margin(t) > 0 && z.p(t) >= TEXT_P / 3) needOcr += ids[row]
        }
        val ocr = if (needOcr.isEmpty()) emptyMap() else ocrLength(needOcr)
        val verdicts = ArrayList<Verdict>()
        for (row in ids.indices) shots[row]?.let { verdicts += judge(row, it, ocr[ids[row]] ?: 0) }

        val order = listOf(CleanupKind.BLURRY, CleanupKind.SCREENSHOT, CleanupKind.DOCUMENT, CleanupKind.ACCIDENTAL)
        return order.mapNotNull { kind ->
            val vs = verdicts.filter { it.kind == kind }.sortedByDescending { it.confidence }
            if (vs.isEmpty()) return@mapNotNull null
            CleanupGroup(
                id = kind.name.lowercase(), kind = kind, photos = vs.map { ids[it.row] }, keep = null,
                summary = listOf(blurb(kind, vs.size)), reasons = vs.associate { ids[it.row] to it.reasons.joinToString("\n") },
                confidence = vs[0].confidence,
            )
        }
    }

    private fun bestText(z: ZeroShot): String = CleanupPrompts.TEXT_KINDS.maxBy { z.p(it) }

    /** All single-photo verdicts for one photo (cleanup.py `judge`, for the kinds the apps show). */
    private fun judge(row: Int, z: ZeroShot, ocr: Int): List<Verdict> {
        val pr = prompts ?: return emptyList()
        val out = ArrayList<Verdict>()
        val st = stats[ids[row]]

        if (st != null) blurry(st)?.let { (conf, reasons) ->
            val m = z.blurMargin
            if (m >= BLUR_VETO) { // otherwise SigLIP isn't convinced it's a mistake (soft-focus art, fog): veto
                val fits = "Looks unintentional: “${CleanupPrompts.BLUR_DEFECT[0]}” fits better than “${pr.texts[z.blurBestOK]}” " +
                    "(${if (m >= 0) "+" else ""}${f(m, 1)} logits)."
                out += Verdict(CleanupKind.BLURRY, row, minOf(0.97f, conf * (0.85f + 0.15f * minOf(1f, m / 4))), reasons + fits)
            }
        }

        // One text label per photo: a receipt is not also a document.
        val kind = bestText(z)
        val margin = z.margin(kind)
        val p = z.p(kind)
        val heavy = ocr >= OCR_DENSE
        if (margin > 0 && (p >= TEXT_P || (heavy && p >= TEXT_P / 3))) {
            val prompt = pr.texts[z.best[kind] ?: 0]
            val reasons = mutableListOf("Best match “$prompt” (p = ${f(p)}), beats the closest ordinary subject “${z.negativeName}” by ${f(margin, 1)} logits.")
            if (heavy) reasons += "Text-heavy: $ocr characters of recognized text."
            val conf = 0.9f * sigmoid(margin + 0.8f * ln(p / TEXT_P)) + (if (heavy) 0.08f else 0f)
            out += Verdict(if (kind == "screenshot") CleanupKind.SCREENSHOT else CleanupKind.DOCUMENT, row, minOf(0.97f, conf), reasons)
        }

        if (st != null) {
            val am = z.margin("accidental")
            val ap = z.p("accidental")
            val prompt = pr.texts[z.best["accidental"] ?: 0]
            val low = lowDetail(st)
            val ok = am >= ACC_MARGIN && ap >= 0.025f && (if ("finger" in prompt) st.finger >= FINGER else low.isNotEmpty())
            if (ok) {
                val reasons = mutableListOf("Best match “$prompt” (p = ${f(ap)}), beats the closest ordinary subject “${z.negativeName}” by ${f(am, 1)} logits.")
                reasons += low
                if (st.finger >= FINGER) {
                    reasons += "A soft skin-coloured blob covers ${Math.round(st.finger * 100)}% more of an edge than the centre (finger on the lens?)."
                }
                val conf = 0.9f * sigmoid(am + 0.8f * ln(ap / 0.05f))
                out += Verdict(CleanupKind.ACCIDENTAL, row, minOf(0.97f, conf), reasons)
            }
        }
        return out
    }
}
