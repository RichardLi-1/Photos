package app.photosearch.search

import app.photosearch.ml.Half
import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp

/**
 * Many keywords per photo (the match card's chips). A port of ios/Core/Search/Tagger.swift; the vocabulary, its text
 * embeddings and per-concept reference statistics come from ml/tag_vocab.py + ml/convert_siglip2.py --part tags.
 *
 * Per photo: score every concept against the stored embedding; keep a concept when P(match) ≥ floor and its z-score
 * against the reference library ≥ zMin; keep the top k by z, plus any `always` concept (people words) with z ≥ alwaysZ;
 * then add each kept concept's synonyms and parents (dog → pet, animal), capped at `max` keywords.
 */
class Tagger(
    val version: Int,
    val concepts: List<Concept>,
    val settings: Settings,
    private val matrix: ShortArray, // concepts.size × dim, fp16
    private val dim: Int,
    private val scale: Float,
    private val bias: Float,
) {
    data class Concept(val term: String, val syn: List<String>, val parents: List<String>, val mean: Float, val std: Float)

    data class Settings(
        val floor: Float, val zMin: Float, val k: Int, val max: Int,
        val always: List<String> = emptyList(), val alwaysZ: Float = Float.POSITIVE_INFINITY,
    )

    private val always: List<Int> = settings.always.toSet().let { wanted -> concepts.indices.filter { concepts[it].term in wanted } }

    init { require(matrix.size == concepts.size * dim) }

    /** Indices of the concepts the photo clearly shows, best first. */
    fun direct(v: FloatArray): List<Int> {
        require(v.size == dim)
        val z = FloatArray(concepts.size)
        val ranked = FloatArray(concepts.size)
        for (i in concepts.indices) {
            var s = 0f
            val o = i * dim
            for (j in 0 until dim) s += Half.toFloat(matrix[o + j]) * v[j]
            val c = concepts[i]
            z[i] = (s - c.mean) / maxOf(c.std, 1e-4f)
            val p = 1f / (1f + exp(-(scale * s + bias)))
            ranked[i] = if (p >= settings.floor && z[i] >= settings.zMin) z[i] else Float.NEGATIVE_INFINITY
        }
        val top = Ranking.topK(ranked, settings.k).toList()
        val picked = top.toHashSet()
        return top + always.filter { z[it] >= settings.alwaysZ && it !in picked }
    }

    /** Lowercase keywords: direct terms first, then their synonyms and parents; deduplicated and capped. */
    fun keywords(v: FloatArray): List<String> {
        val kept = direct(v)
        val seen = HashSet<String>()
        val out = ArrayList<String>()
        for (w in kept.map { concepts[it].term } + kept.flatMap { concepts[it].syn + concepts[it].parents }) {
            if (!seen.add(w)) continue
            out += w
            if (out.size == settings.max) break
        }
        return out
    }

    companion object {
        /** siglip2_tags.json + siglip2_tags.f16 (little-endian fp16 rows), with SigLIP's calibrated scale and bias. */
        fun load(metaJson: String, vectors: ByteBuffer, scale: Float, bias: Float): Tagger {
            val meta = JSONObject(metaJson)
            val dim = meta.getInt("dim")
            val sel = meta.getJSONObject("select")
            val settings = Settings(
                floor = sel.getDouble("floor").toFloat(), zMin = sel.getDouble("z_min").toFloat(),
                k = sel.getInt("k"), max = sel.getInt("max"),
                always = sel.optJSONArray("always")?.let(::strings) ?: emptyList(),
                alwaysZ = if (sel.has("always_z")) sel.getDouble("always_z").toFloat() else Float.POSITIVE_INFINITY,
            )
            val arr = meta.getJSONArray("concepts")
            val concepts = List(arr.length()) { i ->
                val c = arr.getJSONObject(i)
                Concept(
                    c.getString("term"), c.optJSONArray("syn")?.let(::strings) ?: emptyList(),
                    c.optJSONArray("parents")?.let(::strings) ?: emptyList(),
                    c.getDouble("mean").toFloat(), c.getDouble("std").toFloat(),
                )
            }
            val m = ShortArray(concepts.size * dim)
            val b = vectors.duplicate().order(ByteOrder.LITTLE_ENDIAN)
            require(b.remaining() == m.size * 2) { "siglip2_tags.f16 has ${b.remaining()} bytes, expected ${m.size * 2}" }
            b.asShortBuffer().get(m)
            return Tagger(meta.getInt("version"), concepts, settings, m, dim, scale, bias)
        }

        private fun strings(a: JSONArray) = List(a.length()) { a.getString(it) }
    }
}
