package app.photosearch.ui

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.work.WorkInfo
import app.photosearch.AppGraph
import app.photosearch.cleanup.CleanupGroup
import app.photosearch.cleanup.CleanupKind
import app.photosearch.cleanup.DeviceConditions
import app.photosearch.cleanup.StatsWorker
import app.photosearch.index.IndexScheduler
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Which groups the Clean Up screen shows. */
enum class CleanupFilter {
    ALL, DUPLICATES, BLURRY, SCREENSHOTS, DOCUMENTS, ACCIDENTAL;

    fun includes(kind: CleanupKind) = when (this) {
        ALL -> true
        DUPLICATES -> kind.isLookAlike
        BLURRY -> kind == CleanupKind.BLURRY
        SCREENSHOTS -> kind == CleanupKind.SCREENSHOT
        DOCUMENTS -> kind == CleanupKind.DOCUMENT
        ACCIDENTAL -> kind == CleanupKind.ACCIDENTAL
    }
}

/** The background stats pass, for the header line. */
data class StatsStatus(val state: State = State.IDLE, val measured: Int = 0, val total: Int = 0, val reason: String? = null) {
    enum class State { IDLE, RUNNING, PAUSED, FINISHED }
}

data class CleanUpState(
    val groups: List<CleanupGroup> = emptyList(),
    val filter: CleanupFilter = CleanupFilter.ALL,
    val loading: Boolean = false,
    val loaded: Boolean = false,
    val failure: String? = null,
    val deleting: String? = null,                // the group being deleted
    val kept: Map<String, Set<Long>> = emptyMap(), // per group; absent = the defaults (see keptSet)
    val status: StatsStatus = StatsStatus(),
) {
    val visible: List<CleanupGroup> get() = groups.filter { filter.includes(it.kind) }

    /** Look-alikes keep the pre-selected best photo; single-photo groups keep everything, so nothing goes on a guess. */
    fun keptSet(g: CleanupGroup): Set<Long> = kept[g.id] ?: if (g.kind.isLookAlike) setOfNotNull(g.keep) else g.photos.toSet()

    fun isKept(id: Long, g: CleanupGroup) = id in keptSet(g)

    fun toDelete(g: CleanupGroup): List<Long> = keptSet(g).let { k -> g.photos.filter { it !in k } }
}

/**
 * State of the Clean Up screen (docs/mac-app.md "Clean up"; desktop/macos/Sources/UI/CleanUpView.swift `CleanUpModel`):
 * the groups, which photos the user keeps, and the background stats pass. Nothing is deleted until the user taps
 * Delete, and then only through Android's trash dialog (restorable for 30 days).
 */
class CleanUpViewModel(app: Application) : AndroidViewModel(app) {
    private val g = AppGraph.get(app)
    private val _state = MutableStateFlow(CleanUpState())
    val state: StateFlow<CleanUpState> = _state
    private var stale = true
    private var visible = false
    private var reloadJob: Job? = null

    init {
        viewModelScope.launch {
            combine(IndexScheduler.stats(app), IndexScheduler.indexing(app)) { info, indexing -> info to indexing }.collect { (info, indexing) ->
                val (measured, total) = withContext(Dispatchers.IO) { g.db.statsCounts() }
                val before = _state.value.status.state
                val status = status(info, indexing, measured, total)
                _state.update { it.copy(status = status) }
                if (before == StatsStatus.State.RUNNING && status.state != StatsStatus.State.RUNNING) {
                    stale = true
                    if (visible) reload()
                }
            }
        }
    }

    private fun status(info: WorkInfo?, indexing: Boolean, measured: Int, total: Int): StatsStatus {
        val done = info?.progress?.getInt(StatsWorker.KEY_DONE, -1)?.takeIf { it >= 0 } ?: measured
        return when {
            info?.state == WorkInfo.State.RUNNING -> StatsStatus(StatsStatus.State.RUNNING, minOf(done, total), total)
            total > 0 && measured >= total -> StatsStatus(StatsStatus.State.FINISHED, total, total)
            indexing -> StatsStatus(StatsStatus.State.PAUSED, measured, total, "Waiting for indexing")
            info != null -> StatsStatus(StatsStatus.State.PAUSED, measured, total,
                DeviceConditions.pauseReason(getApplication()) ?: "Waiting for battery or charging")
            total > 0 -> StatsStatus(StatsStatus.State.PAUSED, measured, total, "Paused")
            else -> StatsStatus()
        }
    }

    /** The screen opened (on [filter]): compute the groups if anything changed since last time. */
    fun appear(filter: CleanupFilter) {
        visible = true
        _state.update { it.copy(filter = filter) }
        if (stale || !_state.value.loaded) reload()
    }

    fun disappear() { visible = false }

    fun setFilter(f: CleanupFilter) = _state.update { it.copy(filter = f) }

    fun reload() {
        if (reloadJob?.isActive == true) return
        reloadJob = viewModelScope.launch {
            _state.update { it.copy(loading = true, failure = null) }
            try {
                stale = false
                apply(g.cleanup.groups())
                _state.update { it.copy(loaded = true) }
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.update { it.copy(failure = e.message ?: e.javaClass.simpleName) }
            } finally {
                _state.update { it.copy(loading = false) }
            }
        }
    }

    /** New groups; the user's choices survive for groups whose photos didn't change. */
    private fun apply(new: List<CleanupGroup>) = _state.update { s ->
        val before = s.groups.associate { it.id to it.photos.toSet() }
        val after = new.associate { it.id to it.photos.toSet() }
        s.copy(groups = new, kept = s.kept.filterKeys { before[it] != null && before[it] == after[it] })
    }

    fun toggle(id: Long, g: CleanupGroup) = _state.update { s ->
        val k = s.keptSet(g).toMutableSet()
        if (id in k) {
            k -= id
            if (g.kind.isLookAlike && k.isEmpty()) return@update s // "Delete others" always leaves at least one photo
        } else {
            k += id
        }
        s.copy(kept = s.kept + (g.id to k))
    }

    /** Single-photo groups: mark every photo to go, or none. */
    fun markAll(g: CleanupGroup, delete: Boolean) = _state.update { s ->
        s.copy(kept = s.kept + (g.id to if (delete) emptySet() else g.photos.toSet()))
    }

    /** Moves the marked photos to the trash (Android asks first). */
    fun delete(group: CleanupGroup, main: MainViewModel) {
        val victims = _state.value.toDelete(group)
        if (victims.isEmpty() || _state.value.deleting != null) return
        viewModelScope.launch {
            _state.update { it.copy(deleting = group.id) }
            val r = main.trash(victims, "Clean Up: ${group.kind.name.lowercase().replace('_', ' ')}")
            _state.update { it.copy(deleting = null) }
            when (r) {
                is TrashResult.Moved -> {
                    val gone = victims.toSet()
                    _state.update { s ->
                        s.copy(
                            groups = s.groups.mapNotNull { g ->
                                val left = g.photos.filter { it !in gone }
                                if (if (g.kind.isLookAlike) left.size < 2 else left.isEmpty()) null
                                else g.copy(photos = left, keep = g.keep?.takeIf { it !in gone } ?: left.firstOrNull().takeIf { g.kind.isLookAlike })
                            },
                            kept = s.kept.mapValues { (_, v) -> v - gone },
                        )
                    }
                    main.showNotice(if (r.n == 1) "Moved 1 photo to the trash" else "Moved ${r.n} photos to the trash")
                }
                TrashResult.Declined -> Unit
                is TrashResult.Failed -> main.showNotice("Couldn’t delete: ${r.message}")
            }
        }
    }
}
