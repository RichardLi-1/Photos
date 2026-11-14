package app.photosearch.ui

import androidx.activity.compose.PredictiveBackHandler
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.staggeredgrid.LazyVerticalStaggeredGrid
import androidx.compose.foundation.lazy.staggeredgrid.StaggeredGridCells
import androidx.compose.foundation.lazy.staggeredgrid.StaggeredGridItemSpan
import androidx.compose.foundation.lazy.staggeredgrid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.onLongClick
import androidx.compose.ui.semantics.paneTitle
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import app.photosearch.R
import app.photosearch.cleanup.CleanupGroup
import app.photosearch.cleanup.CleanupKind
import kotlinx.coroutines.CancellationException

private const val TILE_LIMIT = 30 // tiles per group before "Show all"

/**
 * Clean Up (docs/mac-app.md "Clean up"; Mac: CleanUpView.swift): groups of photos you may not need, each with its
 * reason and a Delete button. Tap a photo to keep or remove it; long-press opens it.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
fun CleanUpScreen(cvm: CleanUpViewModel, vm: MainViewModel, filter: CleanupFilter, onClose: () -> Unit, onOpenPhoto: (Long) -> Unit) {
    val s by cvm.state.collectAsStateWithLifecycle()
    LaunchedEffect(filter) { cvm.appear(filter) }
    DisposableEffect(Unit) { onDispose { cvm.disappear() } }

    // Predictive back: the screen follows the gesture, then closes.
    var backProgress by remember { mutableFloatStateOf(0f) }
    PredictiveBackHandler { events ->
        try {
            events.collect { backProgress = it.progress }
            onClose()
        } catch (e: CancellationException) {
            throw e
        } finally {
            backProgress = 0f
        }
    }

    val title = stringResource(R.string.clean_up)
    val dir = LocalLayoutDirection.current
    val nav = WindowInsets.safeDrawing.only(WindowInsetsSides.Bottom).asPaddingValues()
    Column(
        Modifier.fillMaxSize()
            .graphicsLayer {
                val k = 1f - 0.08f * backProgress
                scaleX = k; scaleY = k
                translationX = (if (dir == androidx.compose.ui.unit.LayoutDirection.Ltr) 1 else -1) * 32.dp.toPx() * backProgress
            }
            .background(MaterialTheme.colorScheme.background)
            .semantics { paneTitle = title },
    ) {
        Row(
            Modifier.fillMaxWidth().windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Top + WindowInsetsSides.Horizontal))
                .padding(horizontal = 4.dp).heightIn(min = 56.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            IconButton(onClick = onClose) { Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = stringResource(R.string.back)) }
            Text(title, style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f).semantics { heading() })
            if (s.loading) CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
            IconButton(onClick = cvm::reload, enabled = !s.loading) {
                Icon(Icons.Filled.Refresh, contentDescription = stringResource(R.string.refresh))
            }
        }
        val groups = s.visible
        LazyVerticalStaggeredGrid(
            columns = StaggeredGridCells.Adaptive(minSize = 340.dp),
            modifier = Modifier.weight(1f).fillMaxWidth().windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Horizontal)),
            contentPadding = PaddingValues(start = 12.dp, end = 12.dp, top = 4.dp, bottom = nav.calculateBottomPadding() + 24.dp),
            verticalItemSpacing = 12.dp,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            item(key = "header", span = StaggeredGridItemSpan.FullLine) { Header(s, cvm) }
            if (groups.isEmpty()) item(key = "empty", span = StaggeredGridItemSpan.FullLine) { EmptyState(s) }
            items(groups, key = { it.id }) { g -> GroupCard(g, s, cvm, vm, onOpenPhoto) }
        }
    }
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
private fun Header(s: CleanUpState, cvm: CleanUpViewModel) {
    Surface(shape = RoundedCornerShape(20.dp), color = MaterialTheme.colorScheme.surfaceContainer) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(R.string.clean_up_title), style = MaterialTheme.typography.titleMedium, modifier = Modifier.semantics { heading() })
            Text(stringResource(R.string.clean_up_body), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            val st = s.status
            val line = when (st.state) {
                StatsStatus.State.IDLE -> null
                StatsStatus.State.RUNNING -> stringResource(R.string.checking, st.measured, st.total)
                StatsStatus.State.PAUSED -> stringResource(R.string.paused_checked, st.reason ?: "", st.measured, st.total)
                StatsStatus.State.FINISHED -> stringResource(R.string.all_checked, st.total)
            }
            if (line != null) {
                Text(line, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite })
                if (st.state == StatsStatus.State.RUNNING && st.total > 0) {
                    LinearProgressIndicator(progress = { st.measured / st.total.toFloat() }, modifier = Modifier.fillMaxWidth())
                }
            }
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                CleanupFilter.entries.forEach { f ->
                    FilterChip(selected = s.filter == f, onClick = { cvm.setFilter(f) }, label = { Text(stringResource(f.title)) })
                }
            }
        }
    }
}

@Composable
private fun EmptyState(s: CleanUpState) {
    Column(
        Modifier.fillMaxWidth().padding(vertical = 40.dp, horizontal = 24.dp),
        horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        when {
            s.failure != null -> {
                Icon(Icons.Filled.Warning, contentDescription = null, tint = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.size(36.dp))
                Text(stringResource(R.string.couldnt_look), style = MaterialTheme.typography.titleMedium)
                Text(s.failure, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            s.loading || !s.loaded -> {
                CircularProgressIndicator()
                Text(stringResource(R.string.looking), color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            else -> {
                Icon(painterResource(R.drawable.ic_clean_up), contentDescription = null, tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.size(36.dp))
                Text(stringResource(R.string.nothing_to_clean), style = MaterialTheme.typography.titleMedium)
                if (s.status.state == StatsStatus.State.RUNNING) {
                    Text(stringResource(R.string.still_checking), color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
    }
}

/** One group: what it is and why, its photos (tap to keep or remove), and Delete. */
@OptIn(ExperimentalLayoutApi::class, ExperimentalComposeUiApi::class)
@Composable
private fun GroupCard(g: CleanupGroup, s: CleanUpState, cvm: CleanUpViewModel, vm: MainViewModel, onOpenPhoto: (Long) -> Unit) {
    val victims = s.toDelete(g)
    var showAll by rememberSaveable(g.id) { mutableStateOf(false) }
    Surface(shape = RoundedCornerShape(20.dp), color = MaterialTheme.colorScheme.surfaceContainerLow) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(stringResource(g.title), style = MaterialTheme.typography.titleMedium, modifier = Modifier.semantics { heading() })
                Spacer(Modifier.width(8.dp))
                Text("${g.photos.size}", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.weight(1f))
                if (!g.kind.isLookAlike) {
                    TextButton(onClick = { cvm.markAll(g, delete = true) }, modifier = Modifier.heightIn(min = 48.dp)) { Text(stringResource(R.string.select_all)) }
                    TextButton(onClick = { cvm.markAll(g, delete = false) }, modifier = Modifier.heightIn(min = 48.dp)) { Text(stringResource(R.string.select_none)) }
                }
            }
            g.summary.forEach { line -> Text(line, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                (if (showAll) g.photos else g.photos.take(TILE_LIMIT)).forEach { id ->
                    CleanupTile(id, g, s.isKept(id, g), vm, onToggle = { cvm.toggle(id, g) }, onOpen = { onOpenPhoto(id) })
                }
            }
            if (!showAll && g.photos.size > TILE_LIMIT) {
                TextButton(onClick = { showAll = true }, modifier = Modifier.heightIn(min = 48.dp)) { Text(stringResource(R.string.show_all_n, g.photos.size)) }
            }
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                val hint = when {
                    victims.isEmpty() && g.kind.isLookAlike -> stringResource(R.string.nothing_marked)
                    victims.isEmpty() -> stringResource(R.string.tap_to_delete)
                    else -> pluralStringResource(R.plurals.marked_to_delete, victims.size, victims.size)
                }
                Text(hint, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.weight(1f))
                if (s.deleting == g.id) CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
                Button(
                    onClick = { cvm.delete(g, vm) },
                    enabled = victims.isNotEmpty() && s.deleting == null,
                    modifier = Modifier.heightIn(min = 48.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error, contentColor = MaterialTheme.colorScheme.onError),
                ) { Text(stringResource(if (g.kind.isLookAlike) R.string.delete_others else R.string.delete_selected)) }
            }
        }
    }
}

/** A photo in a group: dimmed with a trash badge when marked to go, a check on the one kept (look-alikes). */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun CleanupTile(id: Long, g: CleanupGroup, kept: Boolean, vm: MainViewModel, onToggle: () -> Unit, onOpen: () -> Unit) {
    val reason = g.reasons[id]?.lineSequence()?.firstOrNull() ?: ""
    val caption = when {
        g.kind.isLookAlike && !kept -> stringResource(R.string.delete)
        g.kind.isLookAlike -> stringResource(if (g.keep == id) R.string.keep_best else R.string.keep)
        kept -> reason
        else -> stringResource(R.string.delete_reason, reason)
    }
    val date = vm.date(id) ?: stringResource(R.string.unknown_date)
    val desc = stringResource(R.string.photo_desc, date) + ". " + caption
    val state = stringResource(if (kept) R.string.kept else R.string.marked)
    val toggleLabel = stringResource(if (kept) R.string.mark_to_delete else R.string.keep)
    val openLabel = stringResource(R.string.open)
    val accent = if (kept) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.error
    Column(
        Modifier.width(TILE)
            .combinedClickable(onClickLabel = toggleLabel, onLongClickLabel = openLabel, onLongClick = onOpen, onClick = onToggle)
            .clearAndSetSemantics {
                contentDescription = desc
                stateDescription = state
                onClick(label = toggleLabel) { onToggle(); true }
                onLongClick(label = openLabel) { onOpen(); true }
            },
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Box(
            Modifier.size(TILE).clip(RoundedCornerShape(10.dp))
                .then(if (!kept || g.kind.isLookAlike) Modifier.border(2.5.dp, accent, RoundedCornerShape(10.dp)) else Modifier),
        ) {
            Thumb(id, vm.thumbs, Modifier.matchParentSize())
            if (!kept) Box(Modifier.matchParentSize().background(Color.Black.copy(alpha = 0.4f)))
            val badge = when {
                !kept -> Icons.Filled.Delete
                g.kind.isLookAlike -> Icons.Filled.CheckCircle
                else -> null
            }
            badge?.let {
                Icon(it, contentDescription = null, tint = Color.White,
                    modifier = Modifier.align(Alignment.TopEnd).padding(5.dp).size(24.dp).background(accent, CircleShape).padding(3.dp))
            }
        }
        Text(caption, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 2, overflow = TextOverflow.Ellipsis)
    }
}

private val TILE = 104.dp

private val CleanupFilter.title: Int
    get() = when (this) {
        CleanupFilter.ALL -> R.string.filter_all
        CleanupFilter.DUPLICATES -> R.string.filter_duplicates
        CleanupFilter.BLURRY -> R.string.filter_blurry
        CleanupFilter.SCREENSHOTS -> R.string.filter_screenshots
        CleanupFilter.DOCUMENTS -> R.string.filter_documents
        CleanupFilter.ACCIDENTAL -> R.string.filter_accidental
    }

private val CleanupGroup.title: Int
    get() = when (kind) {
        CleanupKind.EXACT_DUPLICATE -> R.string.kind_exact
        CleanupKind.NEAR_DUPLICATE -> if (burst) R.string.kind_burst else R.string.kind_near
        CleanupKind.BLURRY -> R.string.kind_blurry
        CleanupKind.SCREENSHOT -> R.string.kind_screenshot
        CleanupKind.DOCUMENT -> R.string.kind_document
        CleanupKind.ACCIDENTAL -> R.string.kind_accidental
    }
