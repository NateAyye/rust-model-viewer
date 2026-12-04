# Rust Model Viewer

A small cross-platform 3D viewer for Wavefront `.obj` files, written in Rust with
[`wgpu`](https://wgpu.rs) (rendering) and [`winit`](https://github.com/rust-windowing/winit) (window and input).
It runs natively on Windows (DX12/Vulkan), macOS (Metal) and Linux (Vulkan).

## Run it

```
cargo run --release                 # shows a built-in torus
cargo run --release -- model.obj    # opens a model
```

You can also drag and drop an `.obj` file onto the window.

| Input | Action |
| --- | --- |
| Left-drag | Orbit |
| Right- or middle-drag | Pan |
| Mouse wheel | Zoom |
| `F` | Toggle flat / smooth shading |
| `R` | Reset the view |
| `Esc` | Quit |

## Requirements

- Rust 1.80 or newer (`rustup` from <https://rustup.rs>)
- A GPU driver with Vulkan (Linux, Windows), DX12 (Windows) or Metal (macOS)
- Linux only: a working Wayland or X11 session, plus `libxkbcommon` and `libwayland`
  (on Debian/Ubuntu: `sudo apt install libxkbcommon-dev libwayland-dev pkg-config`)

## Layout

```
core/            std-only crate: Vec3/Mat4, OBJ parser, torus mesh, orbit camera, unit tests
src/main.rs      winit window, input handling
src/gpu.rs       wgpu setup and render pass
src/shader.wgsl  vertex and fragment shader (Blinn-Phong with a headlight)
```

The logic that has no GPU or windowing dependency lives in `core/` so it can be tested anywhere:

```
cd core && cargo test
```

## Supported OBJ features

`v`, `vn` and `f` records, including polygons (fan-triangulated), the `p`, `p/t`, `p//n` and `p/t/n`
corner forms, and negative indices. Materials and texture coordinates are ignored. If a model has no
normals, smooth normals are computed. Models are centered and scaled to fit the view.

## Ideas for next steps

Wireframe overlay, texture and MTL support, a ground grid, picking and selecting vertices, and a
simple mesh editor (move or extrude vertices) are natural extensions.
