package app.photosearch.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.layer.GraphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import app.photosearch.R
import app.photosearch.agent.AgentPlan

/**
 * The Ask / command card above the search field (docs/mac-app.md "Ask and commands"; Mac: CommandCard.swift). A command
 * that changes the library shows what it will do, with thumbnails, and runs only on Confirm. The keyboard's Search key
 * never confirms anything.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun CommandCard(
    card: AssistantCard, results: List<Long>?, vm: MainViewModel, backdrop: GraphicsLayer, maxHeight: Dp,
    onPhoto: (Long) -> Unit, onAlbum: (AlbumInfo) -> Unit, onOpenCleanUp: (AgentPlan.CleanupKind?) -> Unit,
    modifier: Modifier = Modifier,
) {
    val dismiss = { vm.assistant.reset() }
    Glass(backdrop, modifier, shape = RoundedCornerShape(24.dp), strong = true) {
        Column(
            Modifier.heightIn(max = maxHeight).verticalScroll(rememberScrollState()).padding(start = 16.dp, end = 4.dp, top = 4.dp, bottom = 12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            when (val c = card.content) {
                is CardContent.Ask -> {
                    Header(c.question, Icons.Filled.Info, onClose = dismiss)
                    Body(stringResource(R.string.ask_body, c.searched))
                    val hits = results.orEmpty()
                    if (hits.isNotEmpty()) PhotoStrip(vm, hits.take(8), hits.size, onPhoto)
                }
                is CardContent.Working -> Progress(c.text)
                is CardContent.Message -> {
                    Header(c.text, Icons.Filled.Info, bold = false, onClose = dismiss)
                    if (c.albums.isNotEmpty()) {
                        FlowRow(Modifier.padding(end = 12.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            c.albums.forEach { a -> AssistChip(onClick = { onAlbum(a) }, label = { Text("${a.name} (${a.count})") }) }
                        }
                    }
                }
                is CardContent.CleanUp -> {
                    val what = c.kind?.label ?: stringResource(R.string.clean_up_all_kinds)
                    Header(stringResource(R.string.clean_up_card, what), null, bold = false, onClose = dismiss, icon = R.drawable.ic_clean_up)
                    Row(Modifier.fillMaxWidth().padding(end = 12.dp)) {
                        Spacer(Modifier.weight(1f))
                        Button(onClick = { onOpenCleanUp(c.kind); dismiss() }, modifier = Modifier.heightIn(min = 48.dp)) {
                            Text(stringResource(R.string.open_clean_up))
                        }
                    }
                }
                is CardContent.Preview -> {
                    val p = c.preview
                    Header(p.title, if (p.isDelete) Icons.Filled.Delete else Icons.Filled.CheckCircle, onClose = null)
                    Body(p.detail)
                    PhotoStrip(vm, p.photos.take(24), p.photos.size, onPhoto)
                    Row(Modifier.fillMaxWidth().padding(end = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                        Spacer(Modifier.weight(1f))
                        TextButton(onClick = dismiss, modifier = Modifier.heightIn(min = 48.dp)) { Text(stringResource(R.string.cancel)) }
                        Button(
                            onClick = { vm.assistant.confirm() },
                            modifier = Modifier.heightIn(min = 48.dp),
                            colors = if (p.isDelete) ButtonDefaults.buttonColors(
                                containerColor = MaterialTheme.colorScheme.error, contentColor = MaterialTheme.colorScheme.onError,
                            ) else ButtonDefaults.buttonColors(),
                        ) { Text(stringResource(if (p.isDelete) R.string.delete else R.string.confirm)) }
                    }
                }
                is CardContent.Running -> Progress(c.preview.title)
                is CardContent.Done -> Header(c.text, Icons.Filled.CheckCircle, bold = false, onClose = dismiss, live = true)
                is CardContent.Failed -> Header(c.text, Icons.Filled.Warning, bold = false, onClose = dismiss, live = true)
            }
        }
    }
}

@Composable
private fun Header(text: String, vector: ImageVector?, bold: Boolean = true, onClose: (() -> Unit)?, live: Boolean = false, icon: Int? = null) {
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.heightIn(min = 48.dp)) {
        val tint = MaterialTheme.colorScheme.onSurfaceVariant
        when {
            vector != null -> Icon(vector, contentDescription = null, tint = tint, modifier = Modifier.size(20.dp))
            icon != null -> Icon(painterResource(icon), contentDescription = null, tint = tint, modifier = Modifier.size(20.dp))
        }
        Spacer(Modifier.width(10.dp))
        Text(
            text,
            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = if (bold) FontWeight.SemiBold else FontWeight.Normal),
            modifier = Modifier.weight(1f).padding(vertical = 8.dp).then(if (live) Modifier.semantics { liveRegion = LiveRegionMode.Polite } else Modifier),
        )
        if (onClose != null) {
            IconButton(onClick = onClose) { Icon(Icons.Filled.Close, contentDescription = stringResource(R.string.dismiss)) }
        } else {
            Spacer(Modifier.width(12.dp))
        }
    }
}

@Composable
private fun Body(text: String) =
    Text(text, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(end = 12.dp))

@Composable
private fun Progress(text: String) {
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.heightIn(min = 48.dp).semantics { liveRegion = LiveRegionMode.Polite }) {
        CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
        Spacer(Modifier.width(10.dp))
        Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

/** A row of small thumbnails; tapping one opens its match card. */
@Composable
private fun PhotoStrip(vm: MainViewModel, photos: List<Long>, total: Int, onPhoto: (Long) -> Unit) {
    val why = stringResource(R.string.why_matched)
    val unknown = stringResource(R.string.unknown_date)
    Row(
        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(end = 12.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp), verticalAlignment = Alignment.CenterVertically,
    ) {
        photos.forEach { id ->
            val desc = stringResource(R.string.photo_desc, vm.date(id) ?: unknown)
            Thumb(id, vm.thumbs, Modifier.size(56.dp).clip(RoundedCornerShape(8.dp)).clickable(onClickLabel = why) { onPhoto(id) }
                .semantics { contentDescription = desc })
        }
        if (total > photos.size) {
            Text(stringResource(R.string.more_n, total - photos.size), style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(horizontal = 8.dp))
        }
    }
}
