package app.photosearch.search

import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Our own trained "same place" head (search/photosearch/heads.py), exported by ml/export_place_head.py as plain
 * little-endian float32 and applied here in plain Kotlin (port of ios/Core/Search/PlaceHead.swift):
 *     z = normalize(x·Pᵀ + GELU(x·W1ᵀ + b1)·W2ᵀ + b2)        768 → 512 (hidden 1024)
 * It maps SigLIP2 vectors into a space where photos of the same room/place cluster (hotels R@1 0.196 → 0.359).
 */
class PlaceHead(
    val inDim: Int, val hidden: Int, val dim: Int,
    private val projT: FloatArray, private val w1T: FloatArray, private val b1: FloatArray,
    private val w2T: FloatArray, private val b2: FloatArray,
    val fixtureX: List<FloatArray> = emptyList(), val fixtureZ: List<FloatArray> = emptyList(),
) {
    init {
        require(projT.size == inDim * dim && w1T.size == inDim * hidden && b1.size == hidden && w2T.size == hidden * dim && b2.size == dim)
    }

    /** `rows × inDim` row-major unit vectors → `rows × dim` row-major unit vectors. ~1.7 M multiply-adds per row. */
    fun embed(x: FloatArray, rows: Int): FloatArray {
        require(x.size == rows * inDim)
        val out = FloatArray(rows * dim)
        val h = FloatArray(hidden)
        val z = FloatArray(dim)
        for (r in 0 until rows) {
            val xo = r * inDim
            z.fill(0f)
            h.fill(0f)
            for (k in 0 until inDim) { // x·Pᵀ and x·W1ᵀ, row by row of the transposed weights (sequential memory)
                val xv = x[xo + k]
                if (xv == 0f) continue
                val po = k * dim
                for (j in 0 until dim) z[j] += xv * projT[po + j]
                val wo = k * hidden
                for (j in 0 until hidden) h[j] += xv * w1T[wo + j]
            }
            for (j in 0 until hidden) h[j] = gelu(h[j] + b1[j]) // exact GELU (torch nn.GELU default)
            for (k in 0 until hidden) { // + GELU(...)·W2ᵀ
                val hv = h[k]
                if (hv == 0f) continue
                val wo = k * dim
                for (j in 0 until dim) z[j] += hv * w2T[wo + j]
            }
            var norm = 0.0
            for (j in 0 until dim) { z[j] += b2[j]; norm += (z[j] * z[j]).toDouble() }
            val inv = if (norm > 0) (1.0 / sqrt(norm)).toFloat() else 0f
            val oo = r * dim
            for (j in 0 until dim) out[oo + j] = z[j] * inv
        }
        return out
    }

    /** Min cosine between this implementation and PyTorch on the exported fixture (≥ 0.9999 expected). */
    fun parity(): Float {
        if (fixtureX.isEmpty()) return 0f
        val z = embed(FloatArray(fixtureX.size * inDim).also { x -> fixtureX.forEachIndexed { r, v -> v.copyInto(x, r * inDim) } }, fixtureX.size)
        return fixtureZ.indices.minOf { r -> cosine(z.copyOfRange(r * dim, (r + 1) * dim), fixtureZ[r]) }
    }

    companion object {
        /** place_head.json (shapes, offsets, fixture) + place_head.f32 (weights, little-endian float32). */
        fun load(metaJson: String, weights: ByteBuffer): PlaceHead {
            val meta = JSONObject(metaJson)
            val inDim = meta.getInt("in_dim"); val hidden = meta.getInt("hidden"); val dim = meta.getInt("dim")
            val floats = meta.getInt("floats")
            val b = weights.duplicate().order(ByteOrder.LITTLE_ENDIAN)
            require(b.remaining() == floats * 4) { "place_head.f32 has ${b.remaining()} bytes, expected ${floats * 4}" }
            val all = b.asFloatBuffer()
            val tensors = meta.getJSONObject("tensors")
            fun tensor(name: String, vararg shape: Int): FloatArray {
                val t = tensors.getJSONObject(name)
                val s = t.getJSONArray("shape")
                require(s.length() == shape.size && shape.indices.all { s.getInt(it) == shape[it] }) { "place head tensor $name has shape $s" }
                val n = shape.fold(1) { a, x -> a * x }
                val out = FloatArray(n)
                all.position(t.getInt("offset"))
                all.get(out)
                return out
            }
            val fixture = meta.optJSONObject("fixture")
            return PlaceHead(
                inDim, hidden, dim,
                projT = tensor("proj_t", inDim, dim), w1T = tensor("w1_t", inDim, hidden), b1 = tensor("b1", hidden),
                w2T = tensor("w2_t", hidden, dim), b2 = tensor("b2", dim),
                fixtureX = fixture?.getJSONArray("x")?.let(::rows) ?: emptyList(),
                fixtureZ = fixture?.getJSONArray("z")?.let(::rows) ?: emptyList(),
            )
        }

        private fun rows(a: JSONArray): List<FloatArray> = List(a.length()) { r ->
            val row = a.getJSONArray(r)
            FloatArray(row.length()) { row.getDouble(it).toFloat() }
        }

        fun cosine(a: FloatArray, b: FloatArray): Float {
            var ab = 0.0; var aa = 0.0; var bb = 0.0
            for (i in a.indices) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i] }
            return if (aa > 0 && bb > 0) (ab / sqrt(aa * bb)).toFloat() else 0f
        }

        fun gelu(v: Float): Float = 0.5f * v * (1f + erf(v * 0.70710678118654752f))

        /** erf with |error| < 1.2e-7 (Numerical Recipes `erfc`, Chebyshev fit); Kotlin has no erf. */
        fun erf(x: Float): Float {
            val z = abs(x.toDouble())
            val t = 1.0 / (1.0 + 0.5 * z)
            val r = t * exp(
                -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
                    t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))),
            )
            return (if (x >= 0) 1.0 - r else r - 1.0).toFloat()
        }
    }
}
