//! The original vulkanizer demo: 100 000 objects in a 100-unit cube, culled and LOD-selected
//! on the GPU, with the Performance and Settings windows.
//!
//! ```sh
//! cargo run --release --example vulkanizer -- [model.obj ...] [--vertex-pipeline] [--screenshot out.png]
//! ```
//!
//! Without OBJ paths it draws three generated torus knots. Controls: arrow keys or the right
//! mouse button look around, W/A/S/D move, Q/E go down/up, Shift moves faster, Esc quits.

use game_toolkit::prelude::*;
use game_toolkit_vulkanizer::{Camera, Geometry, MeshData, Renderer, Settings, Stats};
use glam::Vec3;
use std::path::PathBuf;

/// The original's background colour: (34, 34, 29) / 255 in linear light, given in sRGB as
/// game-toolkit takes it.
const BACKGROUND: [f32; 4] = [0.4, 0.4, 0.371, 1.0];

/// Number of objects, like the original's `kMaxDrawCount`.
const DRAW_COUNT: u32 = 100_000;

/// Edge length of the cube the objects fill, like the original's `kSpawnCubeSize`.
const SPAWN_CUBE_SIZE: f32 = 100.0;

/// Camera speed in units per second, and with Shift held.
const MOVE_SPEED: [f32; 2] = [4.0, 16.0];

/// Turn speed with the arrow keys, in degrees per second (the original's sensitivity).
const KEY_TURN_SPEED: f32 = 100.0;

/// Turn per pixel of mouse movement with the right button held, in degrees.
const MOUSE_TURN_SPEED: f32 = 0.2;

/// Seconds after start for the `--screenshot` capture.
const SCREENSHOT_DELAY: f32 = 3.0;

/// The command line: OBJ paths and an optional screenshot path.
#[derive(Default)]
struct Args {
    /// OBJ files to load, one mesh each.
    models: Vec<PathBuf>,
    /// Save the window here after [`SCREENSHOT_DELAY`] seconds, then quit.
    screenshot: Option<PathBuf>,
    /// Start with the vertex pipeline even when mesh shaders are available.
    vertex_pipeline: bool,
}

impl Args {
    /// Reads the process arguments.
    fn parse() -> Self {
        let mut args = Self::default();
        let mut iter = std::env::args_os().skip(1);
        while let Some(arg) = iter.next() {
            if arg == "--vertex-pipeline" {
                args.vertex_pipeline = true;
            } else if arg == "--screenshot" {
                args.screenshot = iter.next().map(PathBuf::from);
            } else {
                args.models.push(arg.into());
            }
        }

        args
    }
}

/// The demo state.
struct Demo {
    /// The egui integration for the two windows.
    ui: Ui,
    /// The GPU-driven renderer.
    renderer: Renderer,
    /// The camera the user flies.
    camera: Camera,
    /// The camera for culling and LOD selection; stays put while frozen.
    cull_camera: Camera,
    /// Whether the cull camera is frozen.
    freeze_camera: bool,
    /// The culling switches.
    settings: Settings,
    /// The adapter's name, for the Performance window.
    adapter: String,
    /// The screenshot to take, from the command line.
    screenshot: Option<PathBuf>,
    /// App time in seconds to quit at, one second after the screenshot.
    quit_at: Option<f32>,
    /// Number of triangles at LOD 0 of each mesh, for the Performance window.
    mesh_triangles: Vec<u32>,
}

impl Game for Demo {
    fn init(ctx: &mut Context) -> Result<Self> {
        let args = Args::parse();
        let geometry = load_geometry(&args.models)?;
        let mesh_count = u32::try_from(geometry.meshes.len())?;
        let draws =
            game_toolkit_vulkanizer::scatter(&mut ctx.rng, mesh_count, DRAW_COUNT, SPAWN_CUBE_SIZE);
        let renderer = Renderer::new(ctx.gfx.device(), &geometry, &draws)?;
        let settings = Settings {
            mesh_shading: renderer.mesh_shading_supported() && !args.vertex_pipeline,
            ..Settings::default()
        };

        Ok(Self {
            ui: Ui::new(&ctx.gfx)?,
            renderer,
            camera: Camera::default(),
            cull_camera: Camera::default(),
            freeze_camera: false,
            settings,
            adapter: ctx.gfx.adapter_info().name.clone(),
            screenshot: args.screenshot,
            quit_at: None,
            mesh_triangles: geometry
                .meshes
                .iter()
                .map(|m| m.lods[0].index_count / 3)
                .collect(),
        })
    }

    fn raw_window_event(&mut self, _ctx: &mut Context, event: &winit::event::WindowEvent) -> bool {
        self.ui.on_window_event(event)
    }

    fn update(&mut self, ctx: &mut Context, dt: f32) {
        if ctx.input.key_pressed(Key::Escape) {
            ctx.quit();
        }

        fly(&mut self.camera, &ctx.input, dt);
        if !self.freeze_camera {
            self.cull_camera = self.camera;
        }

        self.take_screenshot(ctx);
    }

    fn render(&mut self, ctx: &mut Context, frame: &mut Frame) {
        let (renderer, camera, cull_camera, settings) = (
            &mut self.renderer,
            &self.camera,
            &self.cull_camera,
            &self.settings,
        );
        frame.clear_color = BACKGROUND;
        frame.custom(&mut ctx.gfx, |pass| {
            renderer.render(pass, camera, cull_camera, settings);
        });

        let stats = self.renderer.stats();
        let supported = self.renderer.mesh_shading_supported();
        let fps = ctx.time.fps;
        let (adapter, triangles) = (&self.adapter, &self.mesh_triangles);
        let (settings, freeze) = (&mut self.settings, &mut self.freeze_camera);
        self.ui.run(&mut ctx.gfx, frame, |ectx| {
            performance_window(ectx, adapter, fps, stats, triangles);
            settings_window(ectx, settings, freeze, supported);
        });
    }
}

impl Demo {
    /// Takes the command-line screenshot once it is due, and quits a second later.
    fn take_screenshot(&mut self, ctx: &mut Context) {
        let elapsed = ctx.time.elapsed.as_secs_f32();
        if elapsed >= SCREENSHOT_DELAY
            && let Some(path) = self.screenshot.take()
        {
            ctx.gfx.request_screenshot(path);
            self.quit_at = Some(elapsed + 1.0);
        }

        if self.quit_at.is_some_and(|at| elapsed >= at) {
            ctx.quit();
        }
    }
}

/// Loads the OBJ files, or makes three torus knots when there are none.
fn load_geometry(paths: &[PathBuf]) -> Result<Geometry> {
    let meshes = if paths.is_empty() {
        vec![
            MeshData::torus_knot(2, 3),
            MeshData::torus_knot(3, 5),
            MeshData::torus_knot(2, 5),
        ]
    } else {
        paths
            .iter()
            .map(|path| {
                MeshData::load_obj(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))
            })
            .collect::<Result<_>>()?
    };

    let mut geometry = Geometry::default();
    for mesh in &meshes {
        geometry.add_mesh(mesh)?;
    }

    Ok(geometry)
}

/// Moves and turns the camera from the keyboard and mouse, like the original's
/// `updateCamera`.
fn fly(camera: &mut Camera, input: &Input, dt: f32) {
    let axis = |positive: Key, negative: Key| {
        f32::from(i8::from(input.key_held(positive)) - i8::from(input.key_held(negative)))
    };

    let turn = KEY_TURN_SPEED * dt;
    camera.turn(
        axis(Key::ArrowRight, Key::ArrowLeft) * turn,
        axis(Key::ArrowUp, Key::ArrowDown) * turn,
    );
    if input.mouse_held(MouseButton::Right) {
        let (dx, dy) = input.mouse_delta();
        camera.turn(dx * MOUSE_TURN_SPEED, -dy * MOUSE_TURN_SPEED);
    }

    let direction = camera.forward() * axis(Key::KeyW, Key::KeyS)
        + camera.right() * axis(Key::KeyD, Key::KeyA)
        + Vec3::Y * axis(Key::KeyE, Key::KeyQ);
    let speed = MOVE_SPEED[usize::from(input.key_held(Key::ShiftLeft))];
    camera.position += direction.normalize_or_zero() * speed * dt;
}

/// The Performance window: adapter, frame rate and draw counts.
fn performance_window(
    ectx: &egui::Context,
    adapter: &str,
    fps: f32,
    stats: Stats,
    triangles: &[u32],
) {
    egui::Window::new("Performance").show(ectx, |ui| {
        ui.label(adapter);
        ui.label(format!("{fps:.0} fps ({:.2} ms)", 1000.0 / fps.max(1.0)));
        ui.separator();
        ui.label(format!("objects: {}", stats.draws));
        ui.label(format!("drawn in pass 1: {}", stats.prepass_draws));
        ui.label(format!("drawn in pass 2: {}", stats.main_draws));
        ui.label(format!(
            "culled: {}",
            stats
                .draws
                .saturating_sub(stats.prepass_draws + stats.main_draws)
        ));
        ui.separator();
        ui.label(format!("triangles per mesh at LOD 0: {triangles:?}"));
    });
}

/// The Settings window: the culling switches, the LOD override and the camera freeze.
fn settings_window(
    ectx: &egui::Context,
    settings: &mut Settings,
    freeze: &mut bool,
    mesh_shading_supported: bool,
) {
    egui::Window::new("Settings")
        .default_pos([10.0, 260.0])
        .show(ectx, |ui| {
            ui.checkbox(freeze, "freeze culling camera");
            ui.add_enabled(
                mesh_shading_supported,
                egui::Checkbox::new(&mut settings.mesh_shading, "mesh shading pipeline"),
            );
            ui.checkbox(&mut settings.mesh_frustum_culling, "mesh frustum culling");
            ui.checkbox(
                &mut settings.mesh_occlusion_culling,
                "mesh occlusion culling",
            );
            let meshlets = mesh_shading_supported && settings.mesh_shading;
            ui.add_enabled(
                meshlets,
                egui::Checkbox::new(&mut settings.meshlet_cone_culling, "meshlet cone culling"),
            );
            ui.add_enabled(
                meshlets,
                egui::Checkbox::new(
                    &mut settings.meshlet_frustum_culling,
                    "meshlet frustum culling",
                ),
            );

            let mut forced = settings.forced_lod.is_some();
            ui.checkbox(&mut forced, "force LOD");
            let mut lod = settings.forced_lod.unwrap_or(0);
            ui.add_enabled(forced, egui::Slider::new(&mut lod, 0..=11).text("LOD"));
            settings.forced_lod = forced.then_some(lod);
        });
}

fn main() -> Result<()> {
    env_logger::init();
    run::<Demo>(AppConfig {
        title: "vulkanizer".into(),
        width: 1280,
        height: 720,
        vsync: false,
        msaa_samples: 1,
        depth_format: Some(game_toolkit_vulkanizer::DEPTH_FORMAT),
        reversed_z: true,
        required_features: game_toolkit_vulkanizer::REQUIRED_FEATURES,
        preferred_features: game_toolkit_vulkanizer::MESH_SHADER_FEATURES,
        experimental_features: game_toolkit_vulkanizer::experimental_features(),
        ..Default::default()
    })
}
