//! Light / dark theme preference, shared by every VENUS rust tool.
//!
//! The preference lives in one file (`~/.config/venus_rust_tools/theme`,
//! containing `dark` or `light`) so switching the theme in any of the tools
//! switches all of them — the next time each one starts. Dark is the default:
//! it is what every tool shipped with before the preference existed.
//!
//! This module is deliberately self-contained (egui + std only, plus the two
//! icon files next to it) so it can be copied verbatim into the other tools'
//! crates.

use std::path::PathBuf;

/// The preference file, under `$XDG_CONFIG_HOME` (or `~/.config`).
fn pref_path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config"))
        })?;
    Some(base.join("venus_rust_tools").join("theme"))
}

/// The saved preference, or dark when there is none (or it is unreadable).
pub fn load() -> egui::Theme {
    match pref_path().and_then(|p| std::fs::read_to_string(p).ok()) {
        Some(s) if s.trim().eq_ignore_ascii_case("light") => egui::Theme::Light,
        _ => egui::Theme::Dark,
    }
}

/// Persist the preference. Best effort: a read-only home directory only
/// costs the user their choice on the next start, not an error dialog.
pub fn save(theme: egui::Theme) {
    let Some(path) = pref_path() else { return };
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(
        path,
        match theme {
            egui::Theme::Light => "light\n",
            egui::Theme::Dark => "dark\n",
        },
    );
}

/// Side of the embedded icons, in pixels, and their size in a button, in
/// points (the body text is ~14 pt).
const ICON_PX: usize = 64;
const ICON_PT: f32 = 16.0;

/// The sun and the moon in full color, the same pictures in every VENUS
/// rust tool (egui draws text, emoji included, as single-color glyphs):
/// the Noto Color Emoji glyphs as raw 64×64 RGBA, next to this file
/// (`theme_sun.rgba`, `theme_moon.rgba`: copy them with it). Loaded once
/// per GUI context.
fn icon(ctx: &egui::Context, sun: bool) -> egui::TextureHandle {
    let id = egui::Id::new(("venus_theme_icon", sun));
    if let Some(tex) = ctx.data(|d| d.get_temp::<egui::TextureHandle>(id)) {
        return tex;
    }
    let rgba: &[u8] = if sun { include_bytes!("theme_sun.rgba") } else { include_bytes!("theme_moon.rgba") };
    let image = egui::ColorImage::from_rgba_unmultiplied([ICON_PX, ICON_PX], rgba);
    let tex = ctx.load_texture(if sun { "theme_sun" } else { "theme_moon" }, image, egui::TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(id, tex.clone()));
    tex
}

/// A sun / moon button that flips the theme of the whole application and
/// saves the choice for every VENUS rust tool. Drop it anywhere in a toolbar.
pub fn toggle_button(ui: &mut egui::Ui) {
    let (sun, tip, next) = match ui.ctx().theme() {
        egui::Theme::Dark => (true, "Switch to the light theme", egui::Theme::Light),
        egui::Theme::Light => (false, "Switch to the dark theme", egui::Theme::Dark),
    };
    let tex = icon(ui.ctx(), sun);
    if ui
        .add(egui::Button::image(egui::Image::new((tex.id(), egui::vec2(ICON_PT, ICON_PT)))))
        .on_hover_text(format!("{tip} (applies to all the VENUS rust tools)"))
        .clicked()
    {
        ui.ctx().set_theme(next);
        save(next);
    }
}
