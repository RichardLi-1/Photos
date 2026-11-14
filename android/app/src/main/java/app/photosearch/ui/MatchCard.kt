package app.photosearch.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.layer.GraphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.paneTitle
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.dp
import app.photosearch.R

/** What the match card can do. */
class MatchCardActions(
    val onMore: () -> Unit,
    val onSamePlace: () -> Unit,
    val onOpen: () -> Unit,
    val onKeyword: (String) -> Unit,
    val onClose: () -> Unit,
)

private const val KEYWORD_LIMIT = 24 // chips shown before "Show all"

/**
 * Why a photo matched (web: MatchCard.tsx; Mac: MatchCard.swift): what it has in common with the current search, its
 * keywords as chips (tap one to search for it), More like this, Same place and Open.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun MatchCardContent(e: Explanation, placeAvailable: Boolean, actions: MatchCardActions, modifier: Modifier = Modifier) {
    var showAll by remember(e.id) { mutableStateOf(false) }
    Column(
        modifier.verticalScroll(rememberScrollState()).padding(start = 16.dp, end = 4.dp, top = 4.dp, bottom = 12.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(e.label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 2, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f).semantics { heading() })
            IconButton(onClick = actions.onClose) { Icon(Icons.Filled.Close, contentDescription = stringResource(R.string.close)) }
        }
        Column(Modifier.padding(end = 12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            if (!e.indexed) {
                Text(stringResource(R.string.not_indexed), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            } else if (e.shared.isNotEmpty()) {
                FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    e.shared.forEach { t ->
                        Text(t, style = MaterialTheme.typography.bodyMedium,
                            modifier = Modifier.clip(RoundedCornerShape(50)).background(MaterialTheme.colorScheme.surfaceVariant)
                                .padding(horizontal = 10.dp, vertical = 4.dp))
                    }
                }
            } else {
                Text(stringResource(R.string.nothing_specific), style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            if (e.textHits.isNotEmpty()) {
                Text(stringResource(R.string.written_in_photo, e.textHits.joinToString(", ")), style = MaterialTheme.typography.bodyMedium)
            }
            e.date?.let { Text(it, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }

            if (e.keywords.isNotEmpty()) {
                Text(stringResource(R.string.keywords), style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 6.dp).semantics { heading() })
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    (if (showAll) e.keywords else e.keywords.take(KEYWORD_LIMIT)).forEach { k ->
                        SuggestionChip(onClick = { actions.onKeyword(k) }, label = { Text(k) })
                    }
                }
                if (!showAll && e.keywords.size > KEYWORD_LIMIT) {
                    TextButton(onClick = { showAll = true }, modifier = Modifier.heightIn(min = 48.dp)) {
                        Text(stringResource(R.string.show_all_n, e.keywords.size))
                    }
                }
            }
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            TextButton(onClick = actions.onMore, modifier = Modifier.heightIn(min = 48.dp)) { Text(stringResource(R.string.more_like_this)) }
            if (placeAvailable && e.indexed) {
                TextButton(onClick = actions.onSamePlace, modifier = Modifier.heightIn(min = 48.dp)) { Text(stringResource(R.string.same_place)) }
            }
            TextButton(onClick = actions.onOpen, modifier = Modifier.heightIn(min = 48.dp)) { Text(stringResource(R.string.open)) }
        }
    }
}

/** Phones: a small glass card beside the tapped photo, over the grid. A tap outside or Back closes it. */
@Composable
fun MatchCardOverlay(e: Explanation, anchor: Rect?, backdrop: GraphicsLayer, placeAvailable: Boolean, actions: MatchCardActions) {
    val title = stringResource(R.string.match_card)
    Box(Modifier.fillMaxSize().pointerInput(Unit) { detectTapGestures { actions.onClose() } })
    BesideAnchor(anchor, Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing)) {
        Glass(
            backdrop,
            Modifier.widthIn(max = 320.dp)
                .pointerInput(Unit) { detectTapGestures { } } // taps on the card itself must not reach the dismiss layer below
                .semantics { paneTitle = title },
            shape = RoundedCornerShape(20.dp), strong = true,
        ) {
            MatchCardContent(e, placeAvailable, actions)
        }
    }
}

/** Large screens: a pane at the end; the grid keeps the rest of the width. */
@Composable
fun MatchCardPane(e: Explanation, placeAvailable: Boolean, actions: MatchCardActions, modifier: Modifier = Modifier) {
    val title = stringResource(R.string.match_card)
    Surface(modifier.fillMaxHeight().width(PANE_WIDTH), color = MaterialTheme.colorScheme.surfaceContainer) {
        MatchCardContent(
            e, placeAvailable, actions,
            Modifier.windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Vertical + WindowInsetsSides.End))
                .semantics { paneTitle = title },
        )
    }
}

val PANE_WIDTH = 360.dp

/** Below the photo if there's room, else above it; horizontally centred on it and kept inside the window. */
@Composable
private fun BesideAnchor(anchor: Rect?, modifier: Modifier, content: @Composable () -> Unit) {
    Layout(content, modifier) { measurables, constraints ->
        val w = constraints.maxWidth
        val h = constraints.maxHeight
        val margin = 12.dp.roundToPx()
        val overlap = 8.dp.roundToPx()
        val keepClear = 120.dp.roundToPx() // the search capsule
        val p = measurables.first().measure(
            Constraints(maxWidth = (w - 2 * margin).coerceAtLeast(0), maxHeight = (h - 2 * margin).coerceAtLeast(0)),
        )
        layout(w, h) {
            // the anchor is in root coordinates; this layout starts at the safe-drawing inset
            val origin = coordinates?.let { c -> c.localToRoot(androidx.compose.ui.geometry.Offset.Zero) }
            val ox = origin?.x ?: 0f
            val oy = origin?.y ?: 0f
            if (anchor == null) {
                p.place((w - p.width) / 2, (h - p.height) / 2)
            } else {
                val x = (anchor.center.x - ox - p.width / 2f).toInt().coerceIn(margin, maxOf(margin, w - p.width - margin))
                val below = (anchor.bottom - oy).toInt() - overlap
                val y = if (below + p.height < h - keepClear) below
                else ((anchor.top - oy).toInt() + overlap - p.height).coerceAtLeast(margin)
                p.place(x, y)
            }
        }
    }
}
