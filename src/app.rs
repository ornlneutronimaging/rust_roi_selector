//! The egui/eframe application: toolbar, image viewer, ROI table, and editing.
//!
//! ROIs are kept as a live, ordered list so they can be selected, edited,
//! toggled between add/subtract, and deleted from the side panel. The exported
//! mask (selected pixels = 1, everything else = 0) is the composite of the
//! list, applied in order.

use crate::colormap::Colormap;
use crate::contrast::{self, BarZone};
use crate::integrate::{integrate, Integration};
use crate::logger;
use crate::loader::{self, Detector, ImageStack, Orientation, Selection};
use crate::roi::{save_mask, Geometry, Tool};

use egui::{Color32, Pos2, Rect, Sense, Stroke, TextureHandle, TextureOptions};
use ndarray::Array2;
use std::path::PathBuf;
use std::sync::mpsc::Receiver;

const UNDO_DEPTH: usize = 24;
const HANDLE_HIT: f32 = 10.0;
const HANDLE_SIZE: f32 = 9.0;
/// Width of the colorbar column: gradient strip + ticks + value labels.
const COLORBAR_WIDTH: f32 = 78.0;

/// Messages sent from the background loading thread to the UI.
enum LoadMsg {
    Progress(loader::LoadProgress),
    Done(anyhow::Result<ImageStack>),
}

/// A loading operation in flight on a background thread.
struct LoadJob {
    rx: Receiver<LoadMsg>,
    progress: loader::LoadProgress,
}

/// One region of interest in the selection.
#[derive(Clone)]
struct Roi {
    id: u32,
    geom: Geometry,
    /// `true` adds to the selection, `false` carves it out.
    additive: bool,
}

impl Roi {
    fn kind(&self) -> &'static str {
        match self.geom {
            Geometry::Rect { .. } => "Rectangle",
            Geometry::Ellipse { .. } => "Ellipse",
            Geometry::Circle { .. } => "Circle",
        }
    }
}

/// A resize grab-point on the selected ROI.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Handle {
    Box { hx: i8, vy: i8 },
    Radius,
}

pub struct RoiApp {
    stack: Option<ImageStack>,
    loading: Option<LoadJob>,

    /// Mask destination given on the command line (`--output`); enables the
    /// "Save mask & quit" one-click workflow used when the app is driven by an
    /// external tool (e.g. a marimo notebook).
    output_path: Option<PathBuf>,
    /// `--called-from-python`: the app was launched by another application
    /// waiting on the mask, so the save button reads "Return to main
    /// application" and hands control back by writing the mask and closing.
    called_from_python: bool,
    /// `--instructions`: text shown in a modal on top of the application at
    /// startup; reopenable from the toolbar while the app runs.
    instructions: Option<String>,
    show_instructions: bool,
    /// `--mask`: pixels pre-selected from an existing mask file (e.g. the
    /// result of a previous session, handed back for editing), kept in the
    /// on-disk orientation and re-oriented like the stack. The composite
    /// starts from it — additive ROIs add on top, subtract ROIs carve from
    /// it — and it is applied only while its shape matches the image.
    initial_mask: Option<Array2<bool>>,
    /// Detector chosen by the user (toolbar combobox / `--detector`), which
    /// decides how TIFF frames are oriented on load; `None` = guess it from
    /// the folder layout (images/tpx1, images/ikonxl, …).
    detector_override: Option<Detector>,
    /// Files of the current stack, reloaded when the detector changes.
    loaded_paths: Vec<PathBuf>,
    /// Directory of the most recently provided data (parent of the first
    /// loaded file — the data folder itself for folder inputs). Used as the
    /// starting location of the "Save mask as…" dialog so the mask lands
    /// next to the data by default.
    data_dir: Option<PathBuf>,
    /// `--save-dir`: starting folder of the "Save mask as…" dialog, taking
    /// precedence over `data_dir`. Set by a calling application whose data
    /// hand-over lives in an ephemeral temp folder (e.g. the marimo
    /// notebooks), so interactively saved masks land somewhere durable.
    save_dir: Option<PathBuf>,

    // Integration / display.
    integration: Integration,
    /// Show the integrated image, or one frame at a time (slider).
    show_integrated: bool,
    /// Frame on screen when not integrated.
    frame_idx: usize,
    integrated: Option<Array2<f32>>,
    data_min: f32,
    data_max: f32,
    vmin: f32,
    vmax: f32,
    /// The auto contrast is the 5–95 % range of the pixel values instead of
    /// their min / max, so a few outliers do not flatten the colorscale.
    /// Display only: the values outside are drawn saturated.
    auto_percentiles: bool,
    colormap: Colormap,

    // Textures.
    img_tex: Option<TextureHandle>,
    mask_tex: Option<TextureHandle>,
    /// Vertical gradient strip of the current colormap, drawn as the colorbar.
    cbar_tex: Option<TextureHandle>,
    img_dirty: bool,
    mask_tex_dirty: bool,

    // ROI model.
    rois: Vec<Roi>,
    next_id: u32,
    selected: Option<u32>,
    selected_count: usize,
    undo: Vec<Vec<Roi>>,

    // Tools.
    tool: Tool,
    subtract: bool,

    // Interaction transients.
    drawing: bool,
    moving: bool,
    resizing: Option<Handle>,
    drag_changed: bool, // an undo snapshot was taken for the current drag
    move_last: Option<(f32, f32)>,
    drag_start: Option<(f32, f32)>,

    // View.
    scale: f32,
    fit_requested: bool,
    /// True while the image is shown at the fit-to-view scale (after a load or
    /// the Fit button), so it follows the viewport when the divider or the
    /// window is resized. A manual zoom (− / + / Ctrl+wheel) clears it.
    fitted: bool,
    /// The viewport size the fitted scale was computed for.
    fitted_viewport: egui::Vec2,
    /// Scroll offset to apply to the image viewport on the next frame, set by
    /// a Ctrl+wheel zoom so the image point under the cursor stays put.
    viewer_scroll: Option<egui::Vec2>,
    cursor: Option<(usize, usize, f32)>,

    status: String,
}

impl RoiApp {
    pub fn new(
        output_path: Option<PathBuf>,
        called_from_python: bool,
        instructions: Option<String>,
        initial_mask: Option<Array2<bool>>,
        save_dir: Option<PathBuf>,
    ) -> Self {
        Self::with_view(output_path, called_from_python, instructions, initial_mask, save_dir, true)
    }

    /// `show_integrated = false` opens on the single-image view (slider
    /// through the frames — the `--single-image` command-line option).
    pub fn with_view(
        output_path: Option<PathBuf>,
        called_from_python: bool,
        instructions: Option<String>,
        initial_mask: Option<Array2<bool>>,
        save_dir: Option<PathBuf>,
        show_integrated: bool,
    ) -> Self {
        let status = match &output_path {
            Some(p) if called_from_python => format!(
                "Draw the region(s) of interest, then 'Return to main application' \
                 sends the mask back (via {})",
                p.display()
            ),
            Some(p) => format!(
                "Draw the region(s) of interest, then 'Save mask & quit' writes the mask to {}",
                p.display()
            ),
            None => "Open a TIFF stack or a .npy image to begin.".to_owned(),
        };
        let status = if initial_mask.is_some() {
            format!(
                "{status} — the previous mask is shown as the starting \
                 selection (add to it, carve from it, or drop it)"
            )
        } else {
            status
        };
        Self {
            stack: None,
            loading: None,
            data_dir: None,
            save_dir,
            output_path,
            called_from_python,
            show_instructions: instructions.is_some(),
            instructions,
            initial_mask,
            detector_override: None,
            loaded_paths: Vec::new(),
            integration: Integration::Sum,
            show_integrated,
            frame_idx: 0,
            integrated: None,
            data_min: 0.0,
            data_max: 1.0,
            vmin: 0.0,
            vmax: 1.0,
            auto_percentiles: false,
            colormap: Colormap::Viridis,
            img_tex: None,
            mask_tex: None,
            cbar_tex: None,
            img_dirty: false,
            mask_tex_dirty: false,
            rois: Vec::new(),
            next_id: 1,
            selected: None,
            selected_count: 0,
            undo: Vec::new(),
            tool: Tool::Rectangle,
            subtract: false,
            drawing: false,
            moving: false,
            resizing: None,
            drag_changed: false,
            move_last: None,
            drag_start: None,
            scale: 1.0,
            fit_requested: false,
            fitted: false,
            fitted_viewport: egui::Vec2::ZERO,
            viewer_scroll: None,
            cursor: None,
            status,
        }
    }

    /// Show `msg` in the status bar and record it in the log.
    fn set_status(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        logger::log(&self.status);
    }

    /// Show `msg` in the status bar and record it as an error.
    fn set_error(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        logger::error(&self.status);
    }

    // ----- instructions modal ----------------------------------------------

    /// Modal shown on top of the application when the caller passed
    /// `--instructions`: an info icon, the caller's text, and a dismiss
    /// button. Clicking outside the dialog or pressing Escape also closes it.
    fn instructions_modal(&mut self, ctx: &egui::Context) {
        if !self.show_instructions {
            return;
        }
        let Some(text) = self.instructions.clone() else {
            self.show_instructions = false;
            return;
        };

        let modal = egui::Modal::new(egui::Id::new("instructions_modal")).show(ctx, |ui| {
            ui.set_max_width(520.0);

            ui.horizontal(|ui| {
                // Info icon: white ℹ on a filled blue disc.
                let (rect, _) =
                    ui.allocate_exact_size(egui::vec2(40.0, 40.0), Sense::hover());
                ui.painter().circle_filled(
                    rect.center(),
                    19.0,
                    Color32::from_rgb(37, 99, 235),
                );
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "ℹ",
                    egui::FontId::proportional(26.0),
                    Color32::WHITE,
                );
                ui.add_space(6.0);
                ui.heading("Instructions");
            });
            ui.separator();
            ui.add_space(4.0);

            egui::ScrollArea::vertical()
                .max_height(400.0)
                .show(ui, |ui| {
                    ui.label(egui::RichText::new(text).size(15.0));
                });

            ui.add_space(10.0);
            ui.vertical_centered(|ui| {
                if ui
                    .button(egui::RichText::new("  Got it  ").size(15.0))
                    .clicked()
                {
                    self.show_instructions = false;
                }
            });
        });
        // Only "Got it" closes the instructions: a click outside the dialog or
        // Escape does not, so they are read before anything else is done.
        let _ = modal;
    }

    // ----- loading & integration -------------------------------------------

    /// Force the detector (hence the orientation) the stack is loaded with,
    /// `None` to go back to the automatic guess (`--detector`).
    pub fn set_detector_override(&mut self, detector: Option<Detector>) {
        self.detector_override = detector;
    }

    /// Detector to load `path` with: the user's override, else the folder
    /// layout.
    fn detector_for(&self, path: &std::path::Path) -> Selection {
        let mut sel = Selection::from_path(path);
        sel.manual = self.detector_override;
        sel
    }

    /// Orientation of the stack on screen (`Identity` when nothing is loaded).
    fn orientation(&self) -> Orientation {
        self.stack.as_ref().map(|s| s.orientation).unwrap_or_default()
    }

    /// Toolbar combobox choosing the detector (hence the orientation on
    /// load): "auto" follows the folder layout, the other entries force one.
    /// Changing it reloads the stack.
    fn detector_combo(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.label("Detector:").on_hover_text(
            "How the frames are oriented on load: Timepix → transposed, CCD → flipped \
             vertically and horizontally, QHY → rotated 90° counterclockwise. 'auto' \
             recognizes the detector from the folder layout (images/tpx1, images/ikonxl, …) \
             for TIFF input and loads .npy input as-is.",
        );
        let auto_text = match self.stack.as_ref() {
            Some(s) if s.detector.is_auto() => format!("auto: {}", s.detector.summary()),
            _ => "auto".to_owned(),
        };
        let current = match self.detector_override {
            None => auto_text.clone(),
            Some(d) => d.label().to_owned(),
        };
        let mut changed = false;
        egui::ComboBox::from_id_salt("detector")
            .selected_text(current)
            .show_ui(ui, |ui| {
                if ui
                    .selectable_label(self.detector_override.is_none(), auto_text)
                    .on_hover_text("Guess the detector from the folder layout")
                    .clicked()
                    && self.detector_override.is_some()
                {
                    self.detector_override = None;
                    changed = true;
                }
                for d in Detector::ALL {
                    if ui
                        .selectable_label(self.detector_override == Some(d), d.label())
                        .on_hover_text(d.description())
                        .clicked()
                        && self.detector_override != Some(d)
                    {
                        self.detector_override = Some(d);
                        changed = true;
                    }
                }
            });
        if let Some(s) = self.stack.as_ref() {
            ui.label(egui::RichText::new(s.orientation.label()).weak())
                .on_hover_text(s.detector.detector().description());
        }
        if changed {
            logger::log(format!(
                "Detector set to {}",
                self.detector_override.map_or("auto", |d| d.label())
            ));
            if !self.loaded_paths.is_empty() {
                self.start_load(self.loaded_paths.clone(), ctx);
            }
        }
    }

    pub fn start_load(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        if paths.is_empty() {
            return;
        }
        // Remember where the data lives so "Save mask as…" starts there.
        self.data_dir = paths
            .first()
            .and_then(|p| p.parent())
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf());
        self.loaded_paths = paths.clone();
        let detector = self.detector_for(&paths[0]);
        let total = paths.len();
        logger::log(format!(
            "Loading {total} file(s) as {} from {}{}",
            detector.summary(),
            paths[0].display(),
            if total > 1 { format!(" … {}", paths[total - 1].display()) } else { String::new() }
        ));
        let (tx, rx) = std::sync::mpsc::channel();
        let progress_tx = tx.clone();
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let result = loader::load_paths_with_progress(&paths, detector, |progress| {
                let _ = progress_tx.send(LoadMsg::Progress(progress.clone()));
                ctx.request_repaint();
            });
            let _ = tx.send(LoadMsg::Done(result));
            ctx.request_repaint();
        });

        self.loading = Some(LoadJob {
            rx,
            progress: loader::LoadProgress {
                files_total: total,
                ..loader::LoadProgress::default()
            },
        });
        self.status = format!("Loading {total} file(s)…");
    }

    fn poll_load(&mut self) {
        let mut result = None;
        if let Some(job) = &mut self.loading {
            while let Ok(msg) = job.rx.try_recv() {
                match msg {
                    LoadMsg::Progress(progress) => {
                        if self.status.starts_with("Loading ") {
                            self.status = format!(
                                "Loading {} image{} from {} file{}…",
                                progress.frames_total,
                                if progress.frames_total == 1 { "" } else { "s" },
                                progress.files_total,
                                if progress.files_total == 1 { "" } else { "s" },
                            );
                        }
                        job.progress = progress;
                    }
                    LoadMsg::Done(res) => result = Some(res),
                }
            }
        }
        if let Some(res) = result {
            self.loading = None;
            match res {
                Ok(stack) => self.apply_stack(stack),
                Err(e) => self.set_error(format!("Load failed: {e:#}")),
            }
        }
    }

    fn apply_stack(&mut self, stack: ImageStack) {
        let n = stack.n_frames();
        let (w, h) = (stack.width, stack.height);
        let first = stack
            .sources
            .first()
            .and_then(|p| p.file_name())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.rois.clear();
        self.next_id = 1;
        self.selected = None;
        self.selected_count = 0;
        self.undo.clear();
        self.drawing = false;
        self.moving = false;
        self.resizing = None;
        self.stack = Some(stack);
        self.recompute_integration();
        self.fit_requested = true;
        self.mask_tex_dirty = true;
        let (detector, orientation) = self
            .stack
            .as_ref()
            .map(|s| (s.detector.summary(), s.orientation))
            .unwrap_or_default();
        self.set_status(format!(
            "Loaded {n} frame(s), {w}×{h} px, {detector}: {orientation} (from {first} …)."
        ));
    }

    fn recompute_integration(&mut self) {
        let Some(stack) = &self.stack else { return };
        let img = if self.show_integrated || stack.frames.len() <= 1 {
            integrate(stack, self.integration)
        } else {
            self.frame_idx = self.frame_idx.min(stack.frames.len() - 1);
            stack.frames[self.frame_idx].clone()
        };

        let (lo, hi) = contrast::data_range(&img);
        self.data_min = lo;
        self.data_max = hi;
        self.integrated = Some(img);
        self.auto_contrast();
    }

    /// The automatic display range of the image on screen: its min / max,
    /// or its 5–95 % range when the outliers are left out.
    fn auto_range(&self) -> (f32, f32) {
        match &self.integrated {
            Some(img) if self.auto_percentiles => {
                contrast::percentile_range(img, contrast::AUTO_PERCENTILES.0, contrast::AUTO_PERCENTILES.1)
            }
            _ => (self.data_min, self.data_max),
        }
    }

    /// Set the display range to the auto range (the Auto button, a
    /// double-click on the colorbar, a new image).
    fn auto_contrast(&mut self) {
        let (lo, hi) = self.auto_range();
        self.vmin = lo;
        self.vmax = hi;
        self.img_dirty = true;
    }

    /// Set the display range as edited on the colorbar.
    fn set_contrast(&mut self, lo: f32, hi: f32) {
        if lo < hi && (lo, hi) != (self.vmin, self.vmax) {
            self.vmin = lo;
            self.vmax = hi;
            self.img_dirty = true;
        }
    }

    // ----- ROI model ----------------------------------------------------------

    fn push_undo(&mut self) {
        self.undo.push(self.rois.clone());
        if self.undo.len() > UNDO_DEPTH {
            self.undo.remove(0);
        }
    }

    fn undo(&mut self) {
        let Some(prev) = self.undo.pop() else { return };
        logger::log(format!("Undo: {} → {} ROI(s)", self.rois.len(), prev.len()));
        self.rois = prev;
        if let Some(sid) = self.selected {
            if !self.rois.iter().any(|r| r.id == sid) {
                self.selected = None;
            }
        }
        self.mask_tex_dirty = true;
    }

    fn clear_rois(&mut self) {
        if self.rois.is_empty() {
            return;
        }
        self.push_undo();
        logger::log(format!("Clear: {} ROI(s) removed", self.rois.len()));
        self.rois.clear();
        self.selected = None;
        self.mask_tex_dirty = true;
    }

    /// Composite the ROI list (in order) into a boolean mask, starting from
    /// the initial mask (`--mask`) when its shape matches the image.
    fn composite_mask(&self) -> Array2<bool> {
        let Some(img) = &self.integrated else {
            return Array2::default((0, 0));
        };
        let (h, w) = (img.shape()[0], img.shape()[1]);
        // The initial mask is kept as on disk; orient it like the stack.
        let base = self
            .initial_mask
            .as_ref()
            .map(|m| self.orientation().apply(m.clone()))
            .filter(|m| m.dim() == (h, w));
        let mut m = base.unwrap_or_else(|| Array2::<bool>::default((h, w)));
        for roi in &self.rois {
            roi.geom.stamp(&mut m, roi.additive);
        }
        m
    }

    fn selected_geom(&self) -> Option<Geometry> {
        let id = self.selected?;
        self.rois.iter().find(|r| r.id == id).map(|r| r.geom)
    }

    fn selected_geom_mut(&mut self) -> Option<&mut Geometry> {
        let id = self.selected?;
        self.rois.iter_mut().find(|r| r.id == id).map(|r| &mut r.geom)
    }

    /// Topmost (last-drawn) ROI containing an image point.
    fn roi_at(&self, p: (f32, f32)) -> Option<u32> {
        self.rois
            .iter()
            .rev()
            .find(|r| r.geom.contains(p.0, p.1))
            .map(|r| r.id)
    }

    fn delete_selected(&mut self) {
        if let Some(sid) = self.selected {
            self.push_undo();
            logger::log(format!("Deleted ROI #{sid}"));
            self.rois.retain(|r| r.id != sid);
            self.selected = None;
            self.mask_tex_dirty = true;
        }
    }

    // ----- textures ---------------------------------------------------------

    fn ensure_img_texture(&mut self, ctx: &egui::Context) {
        if !self.img_dirty {
            return;
        }
        let Some(img) = &self.integrated else { return };
        let (h, w) = (img.shape()[0], img.shape()[1]);
        let span = (self.vmax - self.vmin).max(1e-12);
        let lut = self.colormap.lut();
        let mut buf = vec![0u8; w * h * 4];
        for (i, &v) in img.iter().enumerate() {
            let t = ((v - self.vmin) / span).clamp(0.0, 1.0);
            let idx = ((t * 255.0).round() as usize).min(255);
            let [r, g, b] = lut[idx];
            buf[i * 4] = r;
            buf[i * 4 + 1] = g;
            buf[i * 4 + 2] = b;
            buf[i * 4 + 3] = 255;
        }
        let color = egui::ColorImage::from_rgba_unmultiplied([w, h], &buf);
        self.img_tex = Some(ctx.load_texture("integrated", color, TextureOptions::NEAREST));

        // Colorbar strip: 1×256, high values at the top.
        let mut cbuf = vec![0u8; 256 * 4];
        for j in 0..256 {
            let [r, g, b] = lut[255 - j];
            cbuf[j * 4] = r;
            cbuf[j * 4 + 1] = g;
            cbuf[j * 4 + 2] = b;
            cbuf[j * 4 + 3] = 255;
        }
        let cbar = egui::ColorImage::from_rgba_unmultiplied([1, 256], &cbuf);
        self.cbar_tex = Some(ctx.load_texture("colorbar", cbar, TextureOptions::LINEAR));

        self.img_dirty = false;
    }

    fn ensure_mask_texture(&mut self, ctx: &egui::Context) {
        if !self.mask_tex_dirty {
            return;
        }
        let Some(img) = &self.integrated else {
            self.mask_tex = None;
            self.selected_count = 0;
            self.mask_tex_dirty = false;
            return;
        };
        let (h, w) = (img.shape()[0], img.shape()[1]);
        let mask = self.composite_mask();
        let mut buf = vec![0u8; w * h * 4];
        let mut count = 0usize;
        for (i, &m) in mask.iter().enumerate() {
            if m {
                count += 1;
                buf[i * 4] = 40;
                buf[i * 4 + 1] = 220;
                buf[i * 4 + 2] = 120;
                buf[i * 4 + 3] = 100;
            }
        }
        self.selected_count = count;
        let color = egui::ColorImage::from_rgba_unmultiplied([w, h], &buf);
        self.mask_tex = Some(ctx.load_texture("mask", color, TextureOptions::NEAREST));
        self.mask_tex_dirty = false;
    }

    // ----- file dialogs -----------------------------------------------------

    fn open_files_dialog(&mut self, ctx: &egui::Context) {
        match rfd::FileDialog::new()
            .add_filter("Images", loader::SUPPORTED_EXTENSIONS)
            .set_title("Open TIFF / .npy image(s)")
            .pick_files()
        {
            Some(files) => {
                logger::log(format!("Open Files: {} file(s) picked", files.len()));
                self.start_load(files, ctx);
            }
            None => logger::log("Open Files: dialog cancelled"),
        }
    }

    fn open_folder_dialog(&mut self, ctx: &egui::Context) {
        match rfd::FileDialog::new()
            .set_title("Open a folder of TIFF / .npy images")
            .pick_folder()
        {
            Some(dir) => {
                logger::log(format!("Open Folder: {}", dir.display()));
                match loader::list_supported_in_dir(&dir) {
                    Ok(files) => self.start_load(files, ctx),
                    Err(e) => self.set_error(format!("{e:#}")),
                }
            }
            None => logger::log("Open Folder: dialog cancelled"),
        }
    }

    /// Write the mask to `path`. Returns whether the write succeeded.
    fn write_mask(&mut self, path: &std::path::Path) -> bool {
        let mask = self.composite_mask();
        let count = mask.iter().filter(|&&b| b).count();
        // Align the saved mask with the input files as they are on disk: undo
        // the orientation the loader applied (TIFF input; `.npy` is as-is).
        match save_mask(path, &mask, self.orientation()) {
            Ok(()) => {
                logger::log(format!(
                    "Saved mask ({count} px = 1, {} ROI(s){}, written back as {}) to {}",
                    self.rois.len(),
                    if self.initial_mask.is_some() { " + initial mask" } else { "" },
                    self.orientation().label(),
                    path.display()
                ));
                self.status = format!("Saved mask ({count} px = 1) to {}", path.display());
                true
            }
            Err(e) => {
                self.set_error(format!("Save failed ({}): {e:#}", path.display()));
                false
            }
        }
    }

    fn save_mask_dialog(&mut self) {
        if self.integrated.is_none() {
            self.set_status("Nothing to save — load an image first.");
            return;
        }
        if self.selected_count == 0 {
            self.set_status("Nothing to save — draw at least one region first.");
            return;
        }
        let default_name = self
            .output_path
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "mask.tif".to_owned());
        let mut dialog = rfd::FileDialog::new()
            .add_filter("TIFF mask", &["tif", "tiff"])
            .add_filter("NumPy mask", &["npy"])
            .set_file_name(default_name)
            .set_title("Save ROI mask (1 inside the regions, 0 outside)");
        // Start in --save-dir when the caller provided one (e.g. a notebook
        // whose data hand-over lives in a temp folder), otherwise in the
        // folder the data came from so the mask lands next to the data.
        if let Some(dir) = self.save_dir.as_ref().or(self.data_dir.as_ref()) {
            dialog = dialog.set_directory(dir);
        }
        match dialog.save_file() {
            Some(path) => {
                self.write_mask(&path);
            }
            None => logger::log("Save mask as: dialog cancelled"),
        }
    }

    // ----- UI ---------------------------------------------------------------

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let busy = self.loading.is_some();
            let ctx = ui.ctx().clone();
            if ui
                .add_enabled(!busy, egui::Button::new("📂 Open Files…"))
                .clicked()
            {
                logger::log("▶ Open Files clicked");
                self.open_files_dialog(&ctx);
            }
            if ui
                .add_enabled(!busy, egui::Button::new("📁 Open Folder…"))
                .clicked()
            {
                logger::log("▶ Open Folder clicked");
                self.open_folder_dialog(&ctx);
            }

            ui.separator();
            ui.add_enabled_ui(!busy, |ui| self.detector_combo(ui, &ctx));
            ui.separator();

            let n_frames = self.stack.as_ref().map(|s| s.n_frames()).unwrap_or(0);
            let mut changed = false;
            ui.add_enabled_ui(n_frames > 1, |ui| {
                let view_changed = ui
                    .selectable_value(&mut self.show_integrated, true, "Integrated")
                    .changed()
                    | ui
                        .selectable_value(&mut self.show_integrated, false, "Single image")
                        .changed();
                if view_changed {
                    logger::log(format!(
                        "View: {}",
                        if self.show_integrated { "integrated image" } else { "single image" }
                    ));
                }
                changed |= view_changed;
                if self.show_integrated {
                    let mut method_changed = false;
                    egui::ComboBox::from_id_salt("integration")
                        .selected_text(format!("Integrate: {}", self.integration.label()))
                        .show_ui(ui, |ui| {
                            for m in Integration::ALL {
                                method_changed |= ui
                                    .selectable_value(&mut self.integration, m, m.label())
                                    .changed();
                            }
                        });
                    if method_changed {
                        logger::log(format!("Integration: {}", self.integration.label()));
                    }
                    changed |= method_changed;
                } else {
                    let max = n_frames.saturating_sub(1);
                    let source = self
                        .stack
                        .as_ref()
                        .and_then(|s| s.sources.get(self.frame_idx.min(max)))
                        .and_then(|p| p.file_name())
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    changed |= ui
                        .add(egui::Slider::new(&mut self.frame_idx, 0..=max))
                        .on_hover_text(source)
                        .changed();
                }
            });
            if changed {
                self.recompute_integration();
            }

            ui.separator();

            ui.label("Contrast:");
            let range = self.data_min..=self.data_max;
            // A drag of 200 pixels crosses the current span, whatever the
            // magnitude of the values (counts or transmission).
            let span = (self.vmax - self.vmin).abs();
            let speed = if span > 0.0 { span } else { (self.data_max - self.data_min).max(1.0) } / 200.0;
            let field_hint = "Slide to move this end of the colorscale, or click to type a value — the colorbar can be dragged too";
            let r1 = ui
                .add(egui::DragValue::new(&mut self.vmin).speed(speed).range(range.clone()))
                .on_hover_text(field_hint);
            let r2 = ui
                .add(egui::DragValue::new(&mut self.vmax).speed(speed).range(range))
                .on_hover_text(field_hint);
            if r1.changed() || r2.changed() {
                // Keep the ends ordered: the one being slid stops just short
                // of the other.
                let min_span = (self.data_max - self.data_min).abs() * 1e-4;
                if r1.changed() && self.vmin > self.vmax - min_span {
                    self.vmin = self.vmax - min_span;
                }
                if r2.changed() && self.vmax < self.vmin + min_span {
                    self.vmax = self.vmin + min_span;
                }
                self.img_dirty = true;
            }
            let auto_hint = if self.auto_percentiles {
                "Reset to the 5–95 % range of the pixel values"
            } else {
                "Reset to the min / max of the pixel values"
            };
            if ui.button("Auto").on_hover_text(auto_hint).clicked() {
                self.auto_contrast();
            }
            let warn = ui.visuals().warn_fg_color;
            let pct_label = if self.auto_percentiles {
                egui::RichText::new("5–95 %").color(warn)
            } else {
                egui::RichText::new("5–95 %")
            };
            if ui
                .selectable_label(self.auto_percentiles, pct_label)
                .on_hover_text(
                    "Auto range from the 5th to the 95th percentile of the pixel values instead of their min / max, \
                     so a few outliers (hot pixels, dead pixels) no longer flatten the colorscale. \
                     Display only: the 5 % lowest and 5 % highest values are drawn saturated at the ends of the \
                     colorscale; the data, the ROIs and the mask are not affected.",
                )
                .clicked()
            {
                self.auto_percentiles = !self.auto_percentiles;
                self.auto_contrast();
            }
            if self.auto_percentiles {
                ui.add(
                    egui::Label::new(egui::RichText::new("⚠ display only").small().color(warn))
                        .wrap_mode(egui::TextWrapMode::Extend),
                )
                .on_hover_text("The 5 % lowest and the 5 % highest pixel values are drawn saturated with the end colors of the colorscale; their values, the ROIs and the mask are unchanged");
            }

            ui.separator();

            let mut cmap_changed = false;
            egui::ComboBox::from_id_salt("colormap")
                .selected_text(format!("Colormap: {}", self.colormap.label()))
                .show_ui(ui, |ui| {
                    for c in Colormap::ALL {
                        cmap_changed |= ui
                            .selectable_value(&mut self.colormap, c, c.label())
                            .changed();
                    }
                });
            if cmap_changed {
                self.img_dirty = true;
            }

            if self.instructions.is_some() {
                ui.separator();
                if ui.button("ℹ Instructions").clicked() {
                    self.show_instructions = true;
                }
            }

            if self.initial_mask.is_some() {
                ui.separator();
                if ui
                    .button("🗑 Drop initial mask")
                    .on_hover_text(
                        "Remove the pre-loaded mask (--mask) from the \
                         selection and start from the drawn ROIs only",
                    )
                    .clicked()
                {
                    self.initial_mask = None;
                    self.mask_tex_dirty = true;
                    self.set_status("Initial mask dropped.");
                }
            }

            ui.separator();
            crate::theme::toggle_button(ui);
            crate::zoom::toggle_button(ui);
        });

        ui.horizontal_wrapped(|ui| {
            ui.label("Tool:");
            for t in [Tool::Rectangle, Tool::Ellipse, Tool::Circle] {
                if ui.selectable_value(&mut self.tool, t, t.label()).changed() {
                    logger::log(format!("Tool: {}", t.label()));
                }
            }
            ui.separator();
            if ui
                .checkbox(&mut self.subtract, "Subtract")
                .on_hover_text("New regions carve out of the selection instead of adding")
                .changed()
            {
                logger::log(format!("Subtract mode: {}", self.subtract));
            }

            ui.separator();
            if ui
                .add_enabled(!self.undo.is_empty(), egui::Button::new("↩ Undo"))
                .clicked()
            {
                logger::log("▶ Undo clicked");
                self.undo();
            }
            if ui.button("🗑 Clear").clicked() {
                logger::log("▶ Clear clicked");
                self.clear_rois();
            }

            ui.separator();
            ui.label("Zoom:")
                .on_hover_text("Ctrl + mouse wheel over the image zooms around the cursor");
            if ui.button("−").clicked() {
                self.scale = (self.scale / 1.25).max(0.02);
                self.fitted = false;
            }
            if ui.button("+").clicked() {
                self.scale = (self.scale * 1.25).min(64.0);
                self.fitted = false;
            }
            if ui.button("Fit").clicked() {
                self.fit_requested = true;
            }
            ui.label(format!("{:.0}%", self.scale * 100.0));
        });
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            // Save buttons sit at the far right; lay them out first so the
            // status text on the left can take the remaining width.
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let can_save = self.integrated.is_some() && self.selected_count > 0;
                if let Some(out) = self.output_path.clone() {
                    let (label, hover) = if self.called_from_python {
                        (
                            "↩ Return to main application",
                            format!(
                                "Return the mask to the calling application (written to {}) and close",
                                out.display()
                            ),
                        )
                    } else {
                        (
                            "✅ Save mask & quit",
                            format!("Write the mask to {} and close", out.display()),
                        )
                    };
                    // Once a region is selected this is the next thing to do:
                    // a big filled button, not one of the toolbar's.
                    let button = if can_save {
                        egui::Button::new(
                            egui::RichText::new(label)
                                .size(18.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(22, 140, 70))
                        .stroke(egui::Stroke::new(2.0, Color32::from_rgb(120, 230, 160)))
                        .min_size(egui::vec2(260.0, 44.0))
                    } else {
                        egui::Button::new(label)
                    };
                    if ui
                        .add_enabled(can_save, button)
                        .on_hover_text(hover)
                        .clicked()
                    {
                        logger::log(format!("▶ {label} clicked"));
                        if self.write_mask(&out) {
                            logger::log("Mask written; closing the window to return to the caller");
                            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    }
                }
                if ui
                    .add_enabled(
                        can_save,
                        egui::Button::new(
                            egui::RichText::new("💾 Save mask as…")
                                .size(if can_save { 16.0 } else { 14.0 }),
                        )
                        .min_size(egui::vec2(if can_save { 170.0 } else { 0.0 }, if can_save { 44.0 } else { 0.0 })),
                    )
                    .on_hover_text("Write the 1/0 mask to a .tif or .npy file of your choice")
                    .clicked()
                {
                    logger::log("▶ Save mask as clicked");
                    self.save_mask_dialog();
                }
                ui.separator();
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.label(&self.status);
                    ui.separator();
                    ui.label(format!("selected: {} px", self.selected_count));
                    ui.separator();
                    ui.label(format!("ROIs: {}", self.rois.len()));
                    if let Some((x, y, v)) = self.cursor {
                        ui.separator();
                        ui.label(format!("({x}, {y}) = {v:.4}"));
                    }
                });
            });
        });
    }

    /// The right-hand ROI table: select, edit, toggle add/subtract, delete.
    fn roi_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Regions of Interest");
        ui.add_space(4.0);
        if self.rois.is_empty() {
            ui.label("Draw a rectangle, ellipse, or circle on the image to add it here.");
            return;
        }
        ui.label("Click a row to select; edit values, toggle +/−, or delete.");
        ui.separator();

        let selected = self.selected;
        let mut new_selected = self.selected;
        let mut to_remove: Option<u32> = None;
        let mut changed = false;

        egui::ScrollArea::vertical().show(ui, |ui| {
            for roi in self.rois.iter_mut() {
                let id = roi.id;
                let is_sel = selected == Some(id);
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(is_sel, format!("{} #{id}", roi.kind()))
                            .clicked()
                        {
                            new_selected = Some(id);
                        }
                        let sign = if roi.additive { "+ add" } else { "− sub" };
                        if ui
                            .small_button(sign)
                            .on_hover_text("Toggle add / subtract")
                            .clicked()
                        {
                            roi.additive = !roi.additive;
                            logger::log(format!("ROI #{id} set to {}", if roi.additive { "add" } else { "subtract" }));
                            changed = true;
                        }
                        if ui.small_button("Delete").clicked() {
                            to_remove = Some(id);
                        }
                    });
                    if is_sel {
                        ui.add_space(2.0);
                        if edit_geometry(ui, id, &mut roi.geom) {
                            changed = true;
                        }
                    }
                });
            }
        });

        self.selected = new_selected;
        if let Some(rid) = to_remove {
            self.push_undo();
            logger::log(format!("Deleted ROI #{rid}"));
            self.rois.retain(|r| r.id != rid);
            if self.selected == Some(rid) {
                self.selected = None;
            }
            changed = true;
        }
        if changed {
            self.mask_tex_dirty = true;
        }
    }

    fn viewer(&mut self, ui: &mut egui::Ui) {
        if let Some(job) = &self.loading {
            let p = &job.progress;
            // A stack handed over by NeCTAR is one big .npy: "0 / 1 files"
            // says nothing, so name the images and the bytes instead.
            let text = if p.files_total == 1 {
                format!(
                    "⏳ Loading {} image{} from {} — {} of {}",
                    p.frames_total,
                    if p.frames_total == 1 { "" } else { "s" },
                    if p.current.is_empty() { "1 file" } else { p.current.as_str() },
                    loader::format_bytes(p.bytes_done),
                    loader::format_bytes(p.bytes_total),
                )
            } else {
                format!(
                    "⏳ Loading {} / {} files ({} image{}) — {} of {}",
                    p.files_done,
                    p.files_total,
                    p.frames_total,
                    if p.frames_total == 1 { "" } else { "s" },
                    loader::format_bytes(p.bytes_done),
                    loader::format_bytes(p.bytes_total),
                )
            };
            ui.centered_and_justified(|ui| {
                ui.add_sized(
                    [420.0, 24.0],
                    egui::ProgressBar::new(p.fraction())
                        .show_percentage()
                        .text(text),
                );
            });
            return;
        }

        let Some(img) = &self.integrated else {
            ui.centered_and_justified(|ui| {
                ui.label("No image loaded.");
            });
            return;
        };
        let (h, w) = (img.shape()[0], img.shape()[1]);

        ui.horizontal_top(|ui| {
            let avail = ui.available_size();
            let view_w = (avail.x - COLORBAR_WIDTH - ui.spacing().item_spacing.x).max(50.0);

            // Dragging the divider (or resizing the window) changes the
            // viewport; while the image is in the fitted state it follows,
            // so it never keeps a stale scale after the panel grows or shrinks.
            let viewport = egui::vec2(view_w, avail.y);
            if self.fitted && viewport != self.fitted_viewport {
                self.fit_requested = true;
            }
            if self.fit_requested && w > 0 && h > 0 {
                let s = (viewport.x / w as f32).min(viewport.y / h as f32);
                self.scale = s.clamp(0.02, 64.0);
                self.fit_requested = false;
                self.fitted = true;
                self.fitted_viewport = viewport;
            }

            ui.allocate_ui(egui::vec2(view_w, avail.y), |ui| {
                ui.set_min_size(egui::vec2(view_w, avail.y));
                let mut scroll = egui::ScrollArea::both().auto_shrink([false, false]);
                if let Some(offset) = self.viewer_scroll.take() {
                    scroll = scroll.scroll_offset(offset);
                }
                // A Ctrl+wheel zoom over the image: (image x, image y under
                // the cursor, zoom factor). Applied after the scroll area
                // reports its current offset, so the next frame's scale and
                // offset match.
                let mut wheel_zoom: Option<(f32, f32, f32)> = None;
                let out = scroll.show(ui, |ui| {
                    let size = egui::vec2(w as f32 * self.scale, h as f32 * self.scale);
                    let (rect, response) =
                        ui.allocate_exact_size(size, Sense::click_and_drag());

                    let full_uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
                    let painter = ui.painter_at(rect);
                    if let Some(t) = &self.img_tex {
                        painter.image(t.id(), rect, full_uv, Color32::WHITE);
                    }
                    if let Some(t) = &self.mask_tex {
                        painter.image(t.id(), rect, full_uv, Color32::WHITE);
                    }

                    self.handle_interaction(&painter, rect, &response, w, h);

                    // egui turns Ctrl (Cmd on macOS) + wheel into a zoom
                    // factor instead of a scroll; a pinch arrives the same way.
                    if response.contains_pointer() {
                        let factor = ui.input(|i| i.zoom_delta());
                        if factor != 1.0
                            && let Some(p) = response.hover_pos()
                        {
                            let ix = (p.x - rect.left()) / self.scale;
                            let iy = (p.y - rect.top()) / self.scale;
                            wheel_zoom = Some((ix, iy, factor));
                        }
                    }
                });
                if let Some((ix, iy, factor)) = wheel_zoom {
                    let old = self.scale;
                    let new = (old * factor).clamp(0.02, 64.0);
                    if new != old {
                        // Keep the image point (ix, iy) under the cursor: the
                        // content shifts by its distance to the origin times
                        // the scale change.
                        let offset = out.state.offset + egui::vec2(ix, iy) * (new - old);
                        self.viewer_scroll = Some(offset.max(egui::Vec2::ZERO));
                        self.scale = new;
                        self.fitted = false;
                        ui.ctx().request_repaint();
                    }
                }
            });

            self.colorbar(ui, avail.y);
        });
    }

    /// Vertical colorbar: the colormap gradient with tick labels running from
    /// `vmin` (bottom) to `vmax` (top). Reflects the live contrast settings,
    /// and edits them: drag its top end to move the maximum, its bottom end
    /// the minimum, its middle to shift both; wheel to widen or narrow;
    /// double-click for Auto.
    fn colorbar(&mut self, ui: &mut egui::Ui, height: f32) {
        let Some(tex) = &self.cbar_tex else { return };
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(COLORBAR_WIDTH, height), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        let font = egui::TextStyle::Small.resolve(ui.style());
        let text_color = ui.visuals().text_color();

        // Inset so the top/bottom tick labels are not clipped.
        let pad = font.size * 0.6;
        let bar = Rect::from_min_max(
            Pos2::new(rect.left() + 2.0, rect.top() + pad),
            Pos2::new(rect.left() + 2.0 + 16.0, rect.bottom() - pad),
        );
        if bar.height() < 20.0 {
            return;
        }
        let full_uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        painter.image(tex.id(), bar, full_uv, Color32::WHITE);
        painter.rect_stroke(
            bar,
            egui::CornerRadius::ZERO,
            Stroke::new(1.0, ui.visuals().widgets.noninteractive.fg_stroke.color),
            egui::StrokeKind::Outside,
        );

        // As many ticks as comfortably fit, capped at 7.
        let n_ticks = ((bar.height() / 60.0).floor() as usize + 2).clamp(2, 7);
        for i in 0..n_ticks {
            let t = i as f32 / (n_ticks - 1) as f32;
            let y = bar.bottom() - t * bar.height();
            let v = self.vmin + t * (self.vmax - self.vmin);
            painter.line_segment(
                [Pos2::new(bar.right(), y), Pos2::new(bar.right() + 4.0, y)],
                Stroke::new(1.0, text_color),
            );
            painter.text(
                Pos2::new(bar.right() + 6.0, y),
                egui::Align2::LEFT_CENTER,
                fmt_tick(v),
                font.clone(),
                text_color,
            );
        }
        // Grips at the ends say the bar can be dragged.
        let grip = Stroke::new(1.5, text_color);
        for y in [bar.top() + 3.0, bar.bottom() - 3.0] {
            painter.line_segment(
                [Pos2::new(bar.left() + 3.0, y), Pos2::new(bar.right() - 3.0, y)],
                grip,
            );
        }

        // ----- range edits -----
        let (lo, hi) = (self.vmin as f64, self.vmax as f64);
        let data = (self.data_min as f64, self.data_max as f64);
        let id = response.id;
        let frac_of = |p: Pos2| ((p.y - bar.top()) / bar.height()).clamp(0.0, 1.0);
        if response.drag_started() {
            if let Some(p) = response.interact_pointer_pos() {
                ui.data_mut(|d| d.insert_temp(id, contrast::bar_zone(frac_of(p))));
            }
        }
        let dragging = ui.data(|d| d.get_temp::<BarZone>(id));
        if response.dragged() {
            if let Some(zone) = dragging {
                let dy = (response.drag_delta().y / bar.height()) as f64;
                let (nlo, nhi) = contrast::colorbar_drag(lo, hi, zone, dy, data);
                self.set_contrast(nlo as f32, nhi as f32);
                ui.ctx().set_cursor_icon(match zone {
                    BarZone::Middle => egui::CursorIcon::Grabbing,
                    _ => egui::CursorIcon::ResizeVertical,
                });
            }
        }
        if response.drag_stopped() {
            ui.data_mut(|d| d.remove::<BarZone>(id));
        }
        if response.double_clicked() {
            self.auto_contrast();
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                let factor = (-(scroll as f64) * 0.005).exp();
                let (nlo, nhi) = contrast::colorbar_scale(lo, hi, factor, data);
                self.set_contrast(nlo as f32, nhi as f32);
                // Eat the scroll so the viewer does not zoom or scroll.
                ui.ctx().input_mut(|i| i.smooth_scroll_delta = egui::Vec2::ZERO);
            }
            if dragging.is_none() {
                if let Some(p) = response.hover_pos() {
                    let frac = frac_of(p);
                    ui.ctx().set_cursor_icon(match contrast::bar_zone(frac) {
                        BarZone::Middle => egui::CursorIcon::Grab,
                        _ => egui::CursorIcon::ResizeVertical,
                    });
                    let v = self.vmax + (self.vmin - self.vmax) * frac;
                    let auto = if self.auto_percentiles {
                        "\nAuto = the 5–95 % range of the values (display only: the pixels outside are saturated)"
                    } else {
                        ""
                    };
                    response.on_hover_text(format!(
                        "{}\nDrag the top end to set the maximum, the bottom end the minimum, \
                         the middle to shift both; wheel to widen or narrow; double-click for Auto{auto}",
                        fmt_tick(v)
                    ));
                }
            }
        }
    }

    fn handle_interaction(
        &mut self,
        painter: &egui::Painter,
        rect: Rect,
        response: &egui::Response,
        w: usize,
        h: usize,
    ) {
        let scale = self.scale;
        let to_img =
            |p: Pos2| -> (f32, f32) { ((p.x - rect.left()) / scale, (p.y - rect.top()) / scale) };
        let to_screen =
            |ix: f32, iy: f32| -> Pos2 { Pos2::new(rect.left() + ix * scale, rect.top() + iy * scale) };

        // Cursor read-out.
        self.cursor = None;
        if let Some(p) = response.hover_pos() {
            let (ix, iy) = to_img(p);
            let (xi, yi) = (ix.floor() as i64, iy.floor() as i64);
            if xi >= 0 && yi >= 0 && (xi as usize) < w && (yi as usize) < h {
                let v = self
                    .integrated
                    .as_ref()
                    .map(|m| m[(yi as usize, xi as usize)])
                    .unwrap_or(0.0);
                self.cursor = Some((xi as usize, yi as usize, v));
            }
        }

        // Resize a handle, move the region under the cursor, or draw a new one.
        // Plain click (no drag): select the ROI under the cursor, or deselect.
        if response.clicked() {
            if let Some(p) = response.interact_pointer_pos() {
                self.selected = self.roi_at(to_img(p));
            }
        }

        if response.drag_started() {
            self.drag_changed = false;
            let press = painter
                .ctx()
                .input(|i| i.pointer.press_origin())
                .or_else(|| response.interact_pointer_pos());
            let cur = response.interact_pointer_pos().map(to_img);
            if let Some(sp) = press {
                let start = to_img(sp);
                let mut acted = false;

                // 1) A resize handle on the currently selected ROI.
                if let Some(g) = self.selected_geom() {
                    if let Some(hd) = shape_handles(&g).into_iter().find_map(|(hd, (ix, iy))| {
                        (to_screen(ix, iy).distance(sp) <= HANDLE_HIT).then_some(hd)
                    }) {
                        self.resizing = Some(hd);
                        acted = true;
                    } else if g.contains(start.0, start.1) {
                        self.moving = true;
                        self.move_last = cur.or(Some(start));
                        acted = true;
                    }
                }

                // 2) Otherwise grab whichever ROI is under the cursor.
                if !acted {
                    if let Some(rid) = self.roi_at(start) {
                        self.selected = Some(rid);
                        self.moving = true;
                        self.move_last = cur.or(Some(start));
                        acted = true;
                    }
                }

                // 3) Otherwise start drawing a new ROI (snapshot now, before it
                //    exists, so undo removes it).
                if !acted {
                    self.push_undo();
                    self.drag_changed = true;
                    let id = self.next_id;
                    self.next_id += 1;
                    let geom = Geometry::from_drag(self.tool, start, start);
                    self.rois.push(Roi {
                        id,
                        geom,
                        additive: !self.subtract,
                    });
                    self.selected = Some(id);
                    self.drawing = true;
                    self.drag_start = Some(start);
                }
            }
        }

        if response.dragged() {
            let cur = response.interact_pointer_pos().map(to_img);
            // Snapshot once, on the first real movement of a move/resize.
            if (self.moving || self.resizing.is_some()) && !self.drag_changed {
                self.push_undo();
                self.drag_changed = true;
            }
            if let Some(hd) = self.resizing {
                if let (Some(c), Some(g)) = (cur, self.selected_geom_mut()) {
                    resize_geom(g, hd, c);
                    self.mask_tex_dirty = true;
                }
            } else if self.moving {
                if let (Some(last), Some(c)) = (self.move_last, cur) {
                    if let Some(g) = self.selected_geom_mut() {
                        g.translate(c.0 - last.0, c.1 - last.1);
                        self.mask_tex_dirty = true;
                    }
                    self.move_last = cur;
                }
            } else if self.drawing {
                if let (Some(a), Some(c)) = (self.drag_start, cur) {
                    let new = Geometry::from_drag(self.tool, a, c);
                    if let Some(g) = self.selected_geom_mut() {
                        *g = new;
                        self.mask_tex_dirty = true;
                    }
                }
            }
        }

        if response.drag_stopped() {
            if self.drawing {
                // Drop a region that never grew beyond a click.
                if let Some(a) = self.drag_start {
                    let c = response.interact_pointer_pos().map(to_img).unwrap_or(a);
                    let dist = ((c.0 - a.0).powi(2) + (c.1 - a.1).powi(2)).sqrt();
                    if dist < 1.0 {
                        if let Some(sid) = self.selected {
                            self.rois.retain(|r| r.id != sid);
                            self.selected = None;
                            self.undo.pop(); // discard the snapshot for the no-op
                        }
                    } else if let Some(roi) = self.selected.and_then(|sid| self.rois.iter().find(|r| r.id == sid)) {
                        logger::log(format!(
                            "Drew {} ROI #{} ({}): {}",
                            roi.kind().to_ascii_lowercase(),
                            roi.id,
                            if roi.additive { "add" } else { "subtract" },
                            geom_summary(&roi.geom)
                        ));
                    }
                }
            }
            self.drawing = false;
            self.moving = false;
            self.resizing = None;
            self.drag_changed = false;
            self.move_last = None;
            self.drag_start = None;
        }

        // Hover cursor: resize over a handle, grab inside the selected ROI.
        if !response.dragged() {
            if let (Some(hp), Some(g)) = (response.hover_pos(), self.selected_geom()) {
                let over = shape_handles(&g).into_iter().find_map(|(hd, (ix, iy))| {
                    (to_screen(ix, iy).distance(hp) <= HANDLE_HIT).then_some(hd)
                });
                if let Some(hd) = over {
                    painter.ctx().set_cursor_icon(cursor_for_handle(hd));
                } else {
                    let (ix, iy) = to_img(hp);
                    if g.contains(ix, iy) {
                        painter.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                    }
                }
            }
        }

        // Delete the selected ROI with Delete/Backspace (unless typing).
        if self.selected.is_some()
            && !painter.ctx().egui_wants_keyboard_input()
            && painter.ctx().input(|i| {
                i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace)
            })
        {
            self.delete_selected();
        }

        // Draw every ROI; the selected one shows handles.
        for roi in &self.rois {
            let sel = self.selected == Some(roi.id);
            draw_roi(painter, &roi.geom, roi.additive, sel, &to_screen, scale);
        }
    }
}

/// One-line description of a geometry (image pixels) for the log.
fn geom_summary(geom: &Geometry) -> String {
    match *geom {
        Geometry::Rect { x0, y0, x1, y1 } => format!("x {x0:.1}–{x1:.1}, y {y0:.1}–{y1:.1}"),
        Geometry::Ellipse { cx, cy, rx, ry } => format!("center ({cx:.1}, {cy:.1}), rx {rx:.1}, ry {ry:.1}"),
        Geometry::Circle { cx, cy, r } => format!("center ({cx:.1}, {cy:.1}), r {r:.1}"),
    }
}

/// Compact tick label: plain decimals in a comfortable range, scientific
/// notation for very large/small magnitudes.
fn fmt_tick(v: f32) -> String {
    let a = v.abs();
    if a == 0.0 {
        "0".to_owned()
    } else if a >= 100_000.0 || a < 0.001 {
        format!("{v:.2e}")
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else if a >= 1.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.4}")
    }
}

/// Numeric editor for one ROI's geometry. Returns whether anything changed.
fn edit_geometry(ui: &mut egui::Ui, id: u32, geom: &mut Geometry) -> bool {
    let mut changed = false;
    egui::Grid::new(("roi_grid", id))
        .num_columns(2)
        .spacing([6.0, 2.0])
        .show(ui, |ui| match geom {
            Geometry::Rect { x0, y0, x1, y1 } => {
                let mut x = (*x0).min(*x1);
                let mut y = (*y0).min(*y1);
                let mut w = (*x1 - *x0).abs();
                let mut hh = (*y1 - *y0).abs();
                changed |= field(ui, "X", &mut x);
                changed |= field(ui, "Y", &mut y);
                changed |= field(ui, "Width", &mut w);
                changed |= field(ui, "Height", &mut hh);
                if changed {
                    *x0 = x;
                    *y0 = y;
                    *x1 = x + w.max(0.0);
                    *y1 = y + hh.max(0.0);
                }
            }
            Geometry::Ellipse { cx, cy, rx, ry } => {
                changed |= field(ui, "Center X", cx);
                changed |= field(ui, "Center Y", cy);
                changed |= field(ui, "Radius X", rx);
                changed |= field(ui, "Radius Y", ry);
                if changed {
                    *rx = (*rx).max(0.0);
                    *ry = (*ry).max(0.0);
                }
            }
            Geometry::Circle { cx, cy, r } => {
                changed |= field(ui, "Center X", cx);
                changed |= field(ui, "Center Y", cy);
                changed |= field(ui, "Radius", r);
                if changed {
                    *r = (*r).max(0.0);
                }
            }
        });
    changed
}

fn field(ui: &mut egui::Ui, label: &str, v: &mut f32) -> bool {
    ui.label(label);
    let changed = ui.add(egui::DragValue::new(v).speed(0.5)).changed();
    ui.end_row();
    changed
}

/// Image-space positions of every resize handle for a geometry.
fn shape_handles(geom: &Geometry) -> Vec<(Handle, (f32, f32))> {
    match *geom {
        Geometry::Circle { cx, cy, r } => vec![
            (Handle::Radius, (cx + r, cy)),
            (Handle::Radius, (cx - r, cy)),
            (Handle::Radius, (cx, cy + r)),
            (Handle::Radius, (cx, cy - r)),
        ],
        _ => {
            let (minx, miny, maxx, maxy) = shape_bounds(geom).unwrap();
            let (midx, midy) = ((minx + maxx) * 0.5, (miny + maxy) * 0.5);
            let mut out = Vec::with_capacity(8);
            for vy in [-1i8, 0, 1] {
                for hx in [-1i8, 0, 1] {
                    if hx == 0 && vy == 0 {
                        continue;
                    }
                    let x = match hx {
                        -1 => minx,
                        1 => maxx,
                        _ => midx,
                    };
                    let y = match vy {
                        -1 => miny,
                        1 => maxy,
                        _ => midy,
                    };
                    out.push((Handle::Box { hx, vy }, (x, y)));
                }
            }
            out
        }
    }
}

fn shape_bounds(geom: &Geometry) -> Option<(f32, f32, f32, f32)> {
    match *geom {
        Geometry::Rect { x0, y0, x1, y1 } => Some((x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1))),
        Geometry::Ellipse { cx, cy, rx, ry } => Some((cx - rx, cy - ry, cx + rx, cy + ry)),
        Geometry::Circle { .. } => None,
    }
}

fn resize_geom(geom: &mut Geometry, handle: Handle, p: (f32, f32)) {
    match handle {
        Handle::Radius => {
            if let Geometry::Circle { cx, cy, r } = geom {
                *r = ((p.0 - *cx).powi(2) + (p.1 - *cy).powi(2)).sqrt().max(0.5);
            }
        }
        Handle::Box { hx, vy } => {
            if let Some((mut minx, mut miny, mut maxx, mut maxy)) = shape_bounds(geom) {
                match hx {
                    -1 => minx = p.0,
                    1 => maxx = p.0,
                    _ => {}
                }
                match vy {
                    -1 => miny = p.1,
                    1 => maxy = p.1,
                    _ => {}
                }
                let (x0, x1) = (minx.min(maxx), minx.max(maxx));
                let (y0, y1) = (miny.min(maxy), miny.max(maxy));
                *geom = match *geom {
                    Geometry::Rect { .. } => Geometry::Rect { x0, y0, x1, y1 },
                    Geometry::Ellipse { .. } => Geometry::Ellipse {
                        cx: (x0 + x1) * 0.5,
                        cy: (y0 + y1) * 0.5,
                        rx: (x1 - x0) * 0.5,
                        ry: (y1 - y0) * 0.5,
                    },
                    other => other,
                };
            }
        }
    }
}

fn cursor_for_handle(handle: Handle) -> egui::CursorIcon {
    match handle {
        Handle::Radius => egui::CursorIcon::ResizeHorizontal,
        Handle::Box { hx: 0, .. } => egui::CursorIcon::ResizeVertical,
        Handle::Box { vy: 0, .. } => egui::CursorIcon::ResizeHorizontal,
        Handle::Box { hx, vy } => {
            if hx == vy {
                egui::CursorIcon::ResizeNwSe
            } else {
                egui::CursorIcon::ResizeNeSw
            }
        }
    }
}

/// Draw one ROI outline; if `selected`, add a translucent fill and handles.
fn draw_roi(
    painter: &egui::Painter,
    geom: &Geometry,
    additive: bool,
    selected: bool,
    to_screen: &dyn Fn(f32, f32) -> Pos2,
    scale: f32,
) {
    let (outline, fill) = if additive {
        (
            Color32::from_rgb(0, 220, 160),
            Color32::from_rgba_unmultiplied(0, 220, 160, 60),
        )
    } else {
        (
            Color32::from_rgb(255, 150, 40),
            Color32::from_rgba_unmultiplied(255, 150, 40, 60),
        )
    };
    let stroke = Stroke::new(if selected { 2.0 } else { 1.0 }, outline);

    match *geom {
        Geometry::Rect { x0, y0, x1, y1 } => {
            let r = Rect::from_two_pos(to_screen(x0, y0), to_screen(x1, y1));
            if selected {
                painter.rect_filled(r, egui::CornerRadius::ZERO, fill);
            }
            painter.rect_stroke(r, egui::CornerRadius::ZERO, stroke, egui::StrokeKind::Middle);
        }
        Geometry::Circle { cx, cy, r } => {
            let c = to_screen(cx, cy);
            if selected {
                painter.circle_filled(c, r * scale, fill);
            }
            painter.circle_stroke(c, r * scale, stroke);
        }
        Geometry::Ellipse { cx, cy, rx, ry } => {
            let n = 64;
            let pts: Vec<Pos2> = (0..n)
                .map(|i| {
                    let a = std::f32::consts::TAU * i as f32 / n as f32;
                    to_screen(cx + rx * a.cos(), cy + ry * a.sin())
                })
                .collect();
            if selected {
                painter.add(egui::Shape::convex_polygon(pts.clone(), fill, stroke));
            } else {
                painter.add(egui::Shape::closed_line(pts, stroke));
            }
        }
    }

    if selected {
        let (cx, cy) = geom.center();
        let c = to_screen(cx, cy);
        painter.circle_filled(c, 4.0, outline);
        painter.circle_stroke(c, 4.0, Stroke::new(1.0, Color32::BLACK));

        for (_hd, (ix, iy)) in shape_handles(geom) {
            let r = Rect::from_center_size(to_screen(ix, iy), egui::vec2(HANDLE_SIZE, HANDLE_SIZE));
            painter.rect_filled(r, egui::CornerRadius::ZERO, Color32::WHITE);
            painter.rect_stroke(
                r,
                egui::CornerRadius::ZERO,
                Stroke::new(1.0, Color32::BLACK),
                egui::StrokeKind::Middle,
            );
        }
    }
}

impl eframe::App for RoiApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_load();
        if self.loading.is_some() {
            ctx.request_repaint();
        }

        self.ensure_img_texture(&ctx);
        self.ensure_mask_texture(&ctx);

        egui::Panel::top("toolbar").show(ui, |ui| {
            self.toolbar(ui);
        });
        egui::Panel::bottom("status").show(ui, |ui| {
            self.status_bar(ui);
        });
        egui::Panel::right("rois")
            .resizable(true)
            .default_size(260.0)
            .show(ui, |ui| {
                self.roi_panel(ui);
            });
        egui::CentralPanel::default().show(ui, |ui| {
            self.viewer(ui);
        });

        self.instructions_modal(&ctx);
    }
}
