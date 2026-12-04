//! Cross-platform OBJ model viewer: wgpu for rendering, winit for the window.
//!
//! Controls: left-drag orbit · right/middle-drag pan · wheel zoom
//!           F flat/smooth shading · R reset view · Esc quit · drop an .obj to load it

mod gpu;

use std::path::Path;
use std::sync::Arc;

use viewer_core::{parse_obj, torus, Mesh, OrbitCamera};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

use gpu::Gpu;

const APP_NAME: &str = "Rust Model Viewer";

fn load_model(path: &Path) -> Result<Mesh, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut mesh = parse_obj(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    mesh.normalize_to_unit();
    Ok(mesh)
}

fn title_for(name: &str, mesh: &Mesh) -> String {
    format!("{APP_NAME} — {name} ({} triangles)", mesh.triangle_count())
}

struct App {
    gpu: Option<Gpu>,
    mesh: Mesh,
    name: String,
    camera: OrbitCamera,
    flat_shading: bool,
    left_down: bool,
    pan_down: bool,
    last_cursor: Option<(f64, f64)>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title(title_for(&self.name, &self.mesh))
                        .with_inner_size(LogicalSize::new(1100.0, 750.0)),
                )
                .expect("failed to create window"),
        );
        let gpu = pollster::block_on(Gpu::new(window.clone(), &self.mesh));
        window.request_redraw();
        self.gpu = Some(gpu);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),

            WindowEvent::Resized(size) => {
                gpu.resize(size.width, size.height);
                gpu.window.request_redraw();
            }

            WindowEvent::RedrawRequested => match gpu.render(&self.camera, self.flat_shading) {
                Ok(()) => {}
                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                    gpu.reconfigure();
                    gpu.window.request_redraw();
                }
                Err(wgpu::SurfaceError::OutOfMemory) => event_loop.exit(),
                Err(e) => eprintln!("render error: {e:?}"),
            },

            WindowEvent::MouseInput { state, button, .. } => {
                let down = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.left_down = down,
                    MouseButton::Right | MouseButton::Middle => self.pan_down = down,
                    _ => {}
                }
            }

            WindowEvent::CursorMoved { position, .. } => {
                if let Some((lx, ly)) = self.last_cursor {
                    let (dx, dy) = ((position.x - lx) as f32, (position.y - ly) as f32);
                    if self.left_down {
                        self.camera.orbit(dx, dy);
                        gpu.window.request_redraw();
                    } else if self.pan_down {
                        self.camera.pan(dx, dy, gpu.height());
                        gpu.window.request_redraw();
                    }
                }
                self.last_cursor = Some((position.x, position.y));
            }

            WindowEvent::CursorLeft { .. } => self.last_cursor = None,

            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                self.camera.zoom(steps);
                gpu.window.request_redraw();
            }

            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key,
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                match logical_key {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    Key::Character(ref c) if c.eq_ignore_ascii_case("f") => self.flat_shading = !self.flat_shading,
                    Key::Character(ref c) if c.eq_ignore_ascii_case("r") => self.camera = OrbitCamera::default(),
                    _ => return,
                }
                gpu.window.request_redraw();
            }

            WindowEvent::DroppedFile(path) => match load_model(&path) {
                Ok(mesh) => {
                    gpu.set_mesh(&mesh);
                    self.name = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "model".into());
                    gpu.window.set_title(&title_for(&self.name, &mesh));
                    self.mesh = mesh;
                    self.camera = OrbitCamera::default();
                    gpu.window.request_redraw();
                }
                Err(message) => eprintln!("{message}"),
            },

            _ => {}
        }
    }
}

fn main() {
    // Optional first argument: path to an .obj file. Otherwise show a built-in torus.
    let (mesh, name) = match std::env::args_os().nth(1) {
        Some(arg) => {
            let path = Path::new(&arg);
            match load_model(path) {
                Ok(mesh) => (mesh, path.file_name().unwrap_or_default().to_string_lossy().into_owned()),
                Err(message) => {
                    eprintln!("{message}");
                    std::process::exit(1);
                }
            }
        }
        None => (torus(1.0, 0.38, 96, 48), "built-in torus".to_string()),
    };

    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Wait); // redraw only on input
    let mut app = App {
        gpu: None,
        mesh,
        name,
        camera: OrbitCamera::default(),
        flat_shading: false,
        left_down: false,
        pan_down: false,
        last_cursor: None,
    };
    event_loop.run_app(&mut app).expect("event loop error");
}
