import SwiftUI

/// The app's one glass material. Every floating surface (search capsule, status pills, cards) uses it, so the look
/// lives in exactly one place.
///
/// - iOS 26+ (built with Xcode 26+): real Liquid Glass, `glassEffect`. The system handles refraction, specular rims,
///   Reduce Transparency and Increase Contrast itself.
/// - Earlier: a material with a rim highlight and a soft shadow. Reduce Transparency → opaque system background;
///   Increase Contrast → solid, stronger border.
struct GlassBackground<S: InsettableShape>: ViewModifier {
    var shape: S
    var prominent = false  // denser glass for small text (cards), like the web prototype's "regular" variant
    var interactive = true // reacts to touch (capsule, pills); cards with buttons inside turn it off

    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.colorSchemeContrast) private var contrast
    @Environment(\.colorScheme) private var scheme

    @ViewBuilder func body(content: Content) -> some View {
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            content.glassEffect(glass, in: shape)
        } else {
            legacy(content)
        }
        #else
        legacy(content)
        #endif
    }

    #if compiler(>=6.2)
    @available(iOS 26.0, *)
    private var glass: Glass {
        let base = Glass.regular
        return interactive && !prominent ? base.interactive() : base
    }
    #endif

    private func legacy(_ content: Content) -> some View {
        content
            .background {
                if reduceTransparency || contrast == .increased {
                    shape.fill(Color(.secondarySystemBackground))
                } else {
                    shape.fill(prominent ? .regularMaterial : .ultraThinMaterial)
                        .overlay(shape.fill(LinearGradient(colors: [.white.opacity(scheme == .dark ? 0.08 : 0.22), .clear],
                                                           startPoint: .top, endPoint: .center)))
                }
            }
            .overlay {
                if contrast == .increased {
                    shape.strokeBorder(Color.primary.opacity(0.7), lineWidth: 1.5)
                } else {
                    // the rim catching light: bright top-left, faint far side
                    shape.strokeBorder(LinearGradient(colors: [.white.opacity(scheme == .dark ? 0.35 : 0.7), .white.opacity(0.08)],
                                                      startPoint: .topLeading, endPoint: .bottomTrailing), lineWidth: 1)
                }
            }
            .clipShape(shape)
            .shadow(color: .black.opacity(reduceTransparency ? 0.12 : (scheme == .dark ? 0.45 : 0.16)), radius: 18, y: 8)
    }
}

extension View {
    func glassBackground<S: InsettableShape>(in shape: S, prominent: Bool = false, interactive: Bool = true) -> some View {
        modifier(GlassBackground(shape: shape, prominent: prominent, interactive: interactive))
    }

    /// The primary button of a card: Liquid Glass (tinted) on iOS 26+, bordered prominent before.
    @ViewBuilder func prominentActionStyle(tint: Color = .accentColor) -> some View {
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            self.buttonStyle(.glassProminent).tint(tint)
        } else {
            self.buttonStyle(.borderedProminent).tint(tint)
        }
        #else
        self.buttonStyle(.borderedProminent).tint(tint)
        #endif
    }
}

/// Groups nearby glass shapes so they blend and morph together on iOS 26+ (GlassEffectContainer); a plain stack before.
struct GlassGroup<Content: View>: View {
    var spacing: CGFloat = 10
    @ViewBuilder var content: Content

    var body: some View {
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            GlassEffectContainer(spacing: spacing) { content }
        } else {
            content
        }
        #else
        content
        #endif
    }
}
