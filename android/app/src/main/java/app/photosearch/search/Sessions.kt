package app.photosearch.search

import kotlin.math.asin
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Shooting sessions and session propagation (search.py `_session_propagate`, library.py `assign_sessions`;
 * ios/Core/Search/SearchMath.swift `sessions` / `propagateSessions`). MediaStore redacts GPS without
 * ACCESS_MEDIA_LOCATION, which this app doesn't ask for, so on Android sessions are split by time only.
 */
object Sessions {
    const val GAP_MS = 45 * 60 * 1000L

    /** A session per item (-1 when undated): consecutive in time (< gap) and, when both have GPS, within [km]. */
    fun assign(
        taken: List<Long?>, lat: List<Double?>? = null, lon: List<Double?>? = null, gapMs: Long = GAP_MS, km: Double = 1.0,
    ): IntArray {
        val out = IntArray(taken.size) { -1 }
        val order = taken.indices.filter { taken[it] != null }.sortedBy { taken[it]!! }
        var session = -1
        var prev = -1
        for (i in order) {
            var new = prev < 0 || taken[i]!! - taken[prev]!! > gapMs
            if (!new && lat != null && lon != null) {
                val a = lat[i]; val b = lon[i]; val c = lat[prev]; val d = lon[prev]
                if (a != null && b != null && c != null && d != null) new = haversineKm(a, b, c, d) > km
            }
            if (new) session++
            out[i] = session
            prev = i
        }
        return out
    }

    /** Photos from the same session as a strong visual match inherit most of its score (bed vs bathroom of one room). */
    fun propagate(sim: FloatArray, sessions: IntArray, strong: Float = 0.6f, gain: Float = 0.9f): FloatArray {
        val best = HashMap<Int, Float>()
        for (i in sim.indices) {
            val s = sim[i]
            if (s >= strong && sessions[i] >= 0) best[sessions[i]] = maxOf(best[sessions[i]] ?: -1f, s)
        }
        if (best.isEmpty()) return sim
        val out = sim.copyOf()
        for (i in out.indices) {
            val b = best[sessions[i]] ?: continue
            if (out[i].isFinite()) out[i] = maxOf(out[i], gain * b)
        }
        return out
    }

    fun haversineKm(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val p = Math.PI / 180
        val a = sin((lat2 - lat1) * p / 2).pow(2) + cos(lat1 * p) * cos(lat2 * p) * sin((lon2 - lon1) * p / 2).pow(2)
        return 12742 * asin(sqrt(a))
    }
}
