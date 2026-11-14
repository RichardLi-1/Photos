package app.photosearch.ui

import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext

// Same palette as the web demo (web/src/index.css): white/black canvas, ink, iOS-blue accent.
private val Accent = Color(0xFF0A84FF)
private val AccentLight = Color(0xFF0060DF) // darker on white for 4.5:1 text contrast

private val Light = lightColorScheme(
    primary = AccentLight, onPrimary = Color.White, background = Color.White, onBackground = Color(0xFF111114),
    surface = Color.White, onSurface = Color(0xFF111114), surfaceVariant = Color(0xFFF2F2F5),
    onSurfaceVariant = Color(0xFF5C5C63), surfaceContainerHigh = Color(0xFFF2F2F5), outline = Color(0xFF8E8E93),
)
private val Dark = darkColorScheme(
    primary = Accent, onPrimary = Color.White, background = Color.Black, onBackground = Color(0xFFF5F5F7),
    surface = Color(0xFF121214), onSurface = Color(0xFFF5F5F7), surfaceVariant = Color(0xFF242428),
    onSurfaceVariant = Color(0xFFB0B0B8), surfaceContainerHigh = Color(0xFF242428), outline = Color(0xFF8E8E93),
)

/**
 * Dynamic color (the wallpaper's palette) on Android 12+, the web demo's palette before that; light and dark follow
 * the system. The photo wall keeps a plain white/black canvas either way, so photos aren't tinted by the theme.
 */
@Composable
fun PhotoSearchTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val scheme = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        val ctx = LocalContext.current
        (if (dark) dynamicDarkColorScheme(ctx) else dynamicLightColorScheme(ctx))
            .copy(background = if (dark) Color.Black else Color.White)
    } else if (dark) Dark else Light
    MaterialTheme(colorScheme = scheme, content = content)
}
