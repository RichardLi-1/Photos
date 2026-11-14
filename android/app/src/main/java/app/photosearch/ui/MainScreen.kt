package app.photosearch.ui

import androidx.activity.compose.BackHandler
import androidx.activity.compose.PredictiveBackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBars
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.layer.GraphicsLayer
import androidx.compose.ui.graphics.layer.drawLayer
import androidx.compose.ui.graphics.rememberGraphicsLayer
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import app.photosearch.R
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * The photo wall with one floating search field (search, question or command), the command card above it, multi-select,
 * the match card (beside the photo on phones, a pane on large screens) and Clean Up. Edge to edge on every Android
 * version; Back unwinds Clean Up, the match card, the selection, the card, then the search (with a predictive preview).
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
fun MainScreen(
    vm: MainViewModel, cleanUp: CleanUpViewModel,
    onRequestAccess: () -> Unit, onOpenSettings: () -> Unit, onOpenPhoto: (Long) -> Unit,
) {
    val s by vm.state.collectAsStateWithLifecycle()
    var text by rememberSaveable { mutableStateOf("") }
    var showSettings by rememberSaveable { mutableStateOf(false) }
    var albumPicker by remember { mutableStateOf<List<AlbumInfo>?>(null) }
    var nameDialog by rememberSaveable { mutableStateOf<String?>(null) } // suggested name while the dialog is open
    var anchor by remember { mutableStateOf<Rect?>(null) } // where the tapped photo is, for the match card
    val gridState = rememberLazyGridState()
    val backdrop = rememberGraphicsLayer()
    val focus = LocalFocusManager.current
    val scope = rememberCoroutineScope()
    val dir = LocalLayoutDirection.current
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) vm.search(Query.Image(uri, text.trim()))
    }

    val card = s.card?.takeIf { it.query == s.query } // a card belongs to the grid it was made for
    // Back, lowest priority first (the last enabled handler composed wins).
    var backProgress by remember { mutableFloatStateOf(0f) }
    PredictiveBackHandler(enabled = s.query != null) { events -> // a search shrinks a little, then clears
        try {
            events.collect { backProgress = it.progress }
            text = ""
            vm.search(null)
        } catch (e: CancellationException) {
            throw e
        } finally {
            backProgress = 0f
        }
    }
    BackHandler(enabled = card != null) { vm.assistant.reset() }
    BackHandler(enabled = s.selection.isNotEmpty()) { vm.clearSelection() }
    BackHandler(enabled = s.explanation != null) { vm.dismissExplanation() }

    LaunchedEffect(s.query) { gridState.scrollToItem(0) }
    LaunchedEffect(s.notice) {
        val n = s.notice ?: return@LaunchedEffect
        delay(3000)
        vm.clearNotice(n)
    }

    val ids = s.shown
    val selecting = s.selection.isNotEmpty()
    val bars = WindowInsets.systemBars.asPaddingValues()
    val safe = WindowInsets.safeDrawing.asPaddingValues()
    val actions = s.explanation?.let { e ->
        MatchCardActions(
            onMore = { vm.dismissExplanation(); text = ""; vm.search(Query.Similar(e.id)) },
            onSamePlace = { vm.dismissExplanation(); text = ""; vm.search(Query.SamePlace(e.id)) },
            onOpen = { onOpenPhoto(e.id) },
            onKeyword = { k -> vm.dismissExplanation(); text = k; vm.submit(k) },
            onClose = vm::dismissExplanation,
        )
    }

    BoxWithConstraints(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)) {
        val wide = maxWidth >= 720.dp
        val pane = if (wide && s.explanation != null) PANE_WIDTH else 0.dp
        val cardMax = maxHeight * 0.45f

        Box(Modifier.fillMaxSize().then(if (s.cleanUp != null) Modifier.clearAndSetSemantics { } else Modifier)) {
            // ---- the photo wall (recorded into `backdrop` so the glass can blur it) ----
            Box(
                Modifier.fillMaxSize()
                    .drawWithContent { backdrop.record { this@drawWithContent.drawContent() }; drawLayer(backdrop) }
                    .graphicsLayer { val k = 1f - 0.06f * backProgress; scaleX = k; scaleY = k; alpha = 1f - 0.3f * backProgress },
            ) {
                when {
                    s.access == Access.NONE -> AccessGate(onRequestAccess, onOpenSettings)
                    ids.isEmpty() && !s.searching -> Empty(s)
                    else -> LazyVerticalGrid(
                        columns = GridCells.Adaptive(112.dp),
                        state = gridState,
                        modifier = Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(
                            start = safe.calculateStartPadding(dir), end = safe.calculateEndPadding(dir) + pane,
                            top = bars.calculateTopPadding(), bottom = bars.calculateBottomPadding() + 140.dp,
                        ),
                        horizontalArrangement = Arrangement.spacedBy(2.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        items(ids, key = { it }) { id ->
                            PhotoTile(
                                id, vm, selected = id in s.selection, selecting = selecting,
                                onTap = { coords ->
                                    if (selecting) {
                                        vm.toggleSelect(id)
                                    } else {
                                        focus.clearFocus()
                                        anchor = coords?.takeIf { it.isAttached }?.boundsInRoot()
                                        vm.explain(id)
                                    }
                                },
                                onLongPress = { vm.toggleSelect(id) }, // combinedClickable gives the long-press haptic
                                modifier = Modifier.animateItem(),
                            )
                        }
                    }
                }
            }

            // status-bar scrim so system icons stay legible over photos (edge-to-edge)
            Box(
                Modifier.fillMaxWidth().height(bars.calculateTopPadding() + 12.dp)
                    .background(Brush.verticalGradient(listOf(Color.Black.copy(alpha = 0.35f), Color.Transparent))),
            )

            // Clean Up and Settings, top end
            Row(
                Modifier.align(Alignment.TopEnd).windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Top + WindowInsetsSides.Horizontal))
                    .padding(top = 8.dp, bottom = 8.dp, start = 8.dp, end = 8.dp + pane),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Glass(backdrop, shape = CircleShape, strong = true) {
                    IconButton(onClick = { vm.openCleanUp() }, enabled = s.access != Access.NONE) {
                        Icon(painterResource(R.drawable.ic_clean_up), contentDescription = stringResource(R.string.clean_up))
                    }
                }
                Glass(backdrop, shape = CircleShape, strong = true) {
                    IconButton(onClick = { showSettings = true }) {
                        Icon(Icons.Filled.Settings, contentDescription = stringResource(R.string.settings))
                    }
                }
            }

            // ---- command card, status pill, selection bar, search capsule ----
            Column(
                Modifier.align(Alignment.BottomCenter).fillMaxWidth()
                    .windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Horizontal + WindowInsetsSides.Bottom))
                    .padding(start = 16.dp, top = 16.dp, bottom = 16.dp, end = 16.dp + pane),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                card?.let { c ->
                    CommandCard(
                        c, s.results, vm, backdrop, cardMax,
                        onPhoto = { id -> anchor = null; vm.explain(id) },
                        onAlbum = { a -> text = ""; vm.search(Query.Album(a.id, a.name)) },
                        onOpenCleanUp = { kind -> vm.openCleanUp(Assistant.filterFor(kind)) },
                        modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                    )
                }
                statusLine(s)?.let { line ->
                    Glass(backdrop, shape = RoundedCornerShape(50), strong = true) {
                        Text(
                            line, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurface,
                            maxLines = 2, overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp).semantics { liveRegion = LiveRegionMode.Polite },
                        )
                    }
                }
                if (selecting) {
                    SelectionBar(
                        s.selection.size, backdrop,
                        onAddToAlbum = { scope.launch { albumPicker = vm.albums() } },
                        onSaveAsAlbum = { nameDialog = vm.suggestedAlbumName() },
                        onDelete = { vm.deleteSelection() },
                        onClear = vm::clearSelection,
                    )
                }
                SearchCapsule(
                    backdrop = backdrop,
                    text = text,
                    onText = { text = it },
                    image = (s.query as? Query.Image)?.uri,
                    enabled = s.access != Access.NONE,
                    placeholder = if (s.counts.total > 0) stringResource(R.string.search_hint_n, s.counts.total) else stringResource(R.string.search_hint),
                    onSearch = {
                        focus.clearFocus()
                        val img = (s.query as? Query.Image)?.uri
                        when {
                            img != null -> vm.search(Query.Image(img, text.trim()))
                            text.isNotBlank() -> vm.submit(text)
                        }
                    },
                    onClear = { text = ""; vm.search(null) },
                    onPickPhoto = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                )
            }

            if (!wide && actions != null) s.explanation?.let { e -> MatchCardOverlay(e, anchor, backdrop, s.placeAvailable, actions) }
            if (wide && actions != null) s.explanation?.let { e ->
                MatchCardPane(e, s.placeAvailable, actions, Modifier.align(Alignment.CenterEnd))
            }
        }

        s.cleanUp?.let { f -> CleanUpScreen(cleanUp, vm, f, onClose = vm::closeCleanUp, onOpenPhoto = onOpenPhoto) }
    }

    if (showSettings) SettingsSheet(vm, cleanUp, s, onDismiss = { showSettings = false }, onRequestAccess = onRequestAccess, onOpenSettings = onOpenSettings)
    albumPicker?.let { albums ->
        AlbumPickerDialog(
            albums,
            onPick = { a -> albumPicker = null; vm.addSelectionToAlbum(a) },
            onNew = { albumPicker = null; nameDialog = "" },
            onDismiss = { albumPicker = null },
        )
    }
    nameDialog?.let { suggested ->
        AlbumNameDialog(
            suggested, s.selection.size,
            onCreate = { name -> nameDialog = null; vm.saveSelectionAsAlbum(name) },
            onDismiss = { nameDialog = null },
        )
    }
}

/** One photo in the grid. Tap: why it matched (or toggle while selecting). Long-press: select. */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun PhotoTile(
    id: Long, vm: MainViewModel, selected: Boolean, selecting: Boolean,
    onTap: (LayoutCoordinates?) -> Unit, onLongPress: () -> Unit, modifier: Modifier = Modifier,
) {
    val desc = stringResource(R.string.photo_desc, vm.date(id) ?: stringResource(R.string.unknown_date))
    val why = stringResource(R.string.why_matched)
    val select = stringResource(R.string.select)
    val state = stringResource(if (selected) R.string.selected else R.string.not_selected)
    val coords = remember { arrayOfNulls<LayoutCoordinates>(1) } // not state: no recomposition while scrolling
    Box(
        modifier.aspectRatio(1f)
            .onGloballyPositioned { coords[0] = it }
            .combinedClickable(
                onClickLabel = if (selecting) select else why,
                onLongClickLabel = select,
                onLongClick = onLongPress,
                onClick = { onTap(coords[0]) },
            )
            .semantics {
                contentDescription = desc
                if (selecting) {
                    this.selected = selected
                    stateDescription = state
                }
            },
    ) {
        Thumb(id, vm.thumbs, Modifier.matchParentSize().graphicsLayer { val k = if (selected) 0.86f else 1f; scaleX = k; scaleY = k })
        if (selected) {
            Icon(
                Icons.Filled.CheckCircle, contentDescription = null, tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.align(Alignment.TopEnd).padding(6.dp).size(24.dp).background(Color.White, CircleShape),
            )
        }
    }
}

private fun statusLine(s: UiState): String? = when {
    s.notice != null -> s.notice
    s.modelsMissing -> "Search model not installed — see README"
    s.searching && s.status != null -> s.status
    s.searching -> "Searching…"
    s.status != null -> s.status
    s.progress != null -> "Indexing on device… ${s.progress.first} of ${s.progress.second}"
    s.counts.total > 0 && s.counts.embedded < s.counts.total - s.counts.failed -> "${s.counts.embedded} of ${s.counts.total} photos indexed"
    else -> null
}

@Composable
private fun SearchCapsule(
    backdrop: GraphicsLayer,
    text: String, onText: (String) -> Unit, image: android.net.Uri?, enabled: Boolean, placeholder: String,
    onSearch: () -> Unit, onClear: () -> Unit, onPickPhoto: () -> Unit,
) {
    val onSurface = MaterialTheme.colorScheme.onSurface
    Glass(backdrop, Modifier.widthIn(max = 720.dp).fillMaxWidth(), shape = RoundedCornerShape(32.dp), strong = true) {
        Row(
            Modifier.heightIn(min = 64.dp).padding(start = 20.dp, end = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(Icons.Filled.Search, contentDescription = null, tint = onSurface.copy(alpha = 0.6f))
            Spacer(Modifier.size(12.dp))
            if (image != null) {
                Icon(painterResource(R.drawable.ic_photo_search), contentDescription = stringResource(R.string.searching_by_photo),
                    tint = MaterialTheme.colorScheme.primary, modifier = Modifier.padding(end = 8.dp))
            }
            val hint = if (image != null) stringResource(R.string.refine_hint) else placeholder
            BasicTextField(
                value = text, onValueChange = onText, enabled = enabled, singleLine = true,
                textStyle = MaterialTheme.typography.titleLarge.copy(color = onSurface),
                cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                keyboardActions = KeyboardActions(onSearch = { onSearch() }),
                modifier = Modifier.weight(1f).padding(vertical = 14.dp).semantics { contentDescription = hint },
                decorationBox = { inner ->
                    Box {
                        if (text.isEmpty()) Text(hint, style = MaterialTheme.typography.titleLarge, color = onSurface.copy(alpha = 0.55f),
                            maxLines = 1, overflow = TextOverflow.Ellipsis)
                        inner()
                    }
                },
            )
            if (text.isNotEmpty() || image != null) {
                IconButton(onClick = onClear) { Icon(Icons.Filled.Close, contentDescription = stringResource(R.string.clear)) }
            }
            IconButton(onClick = onPickPhoto, enabled = enabled) {
                Icon(painterResource(R.drawable.ic_photo_search), contentDescription = stringResource(R.string.search_with_photo))
            }
        }
    }
}

@Composable
private fun AccessGate(onRequestAccess: () -> Unit, onOpenSettings: () -> Unit) {
    Column(
        Modifier.fillMaxSize().padding(WindowInsets.safeDrawing.asPaddingValues()).padding(32.dp),
        verticalArrangement = Arrangement.Center, horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(stringResource(R.string.access_title), style = MaterialTheme.typography.headlineSmall)
        Spacer(Modifier.size(12.dp))
        Text(stringResource(R.string.access_body), style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.size(24.dp))
        Button(onClick = onRequestAccess, modifier = Modifier.heightIn(min = 48.dp)) { Text(stringResource(R.string.allow_access)) }
        TextButton(onClick = onOpenSettings, modifier = Modifier.heightIn(min = 48.dp)) { Text(stringResource(R.string.open_settings)) }
    }
}

@Composable
private fun Empty(s: UiState) {
    Box(Modifier.fillMaxSize().padding(32.dp), contentAlignment = Alignment.Center) {
        Text(
            if (s.query != null) stringResource(R.string.no_results) else stringResource(R.string.no_photos),
            style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}
