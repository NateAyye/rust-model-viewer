//! Dependency-free core for the model viewer: minimal math, Wavefront OBJ
//! loading, a procedural torus, and an orbit camera. Everything here is pure
//! Rust (std only) so it builds and tests identically on Windows, macOS, Linux.

use std::collections::HashMap;
use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};

// ───────────────────────────── math ─────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Vec3 = Vec3 { x: 0.0, y: 0.0, z: 0.0 };

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Vec3 { x, y, z }
    }

    pub fn from_array(a: [f32; 3]) -> Self {
        Vec3::new(a[0], a[1], a[2])
    }

    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    /// Unit-length copy, or `Vec3::ZERO` if the vector is (almost) zero.
    pub fn normalize(self) -> Vec3 {
        let l = self.length();
        if l > 1e-12 {
            self * (1.0 / l)
        } else {
            Vec3::ZERO
        }
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Vec3;
    fn mul(self, s: f32) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Neg for Vec3 {
    type Output = Vec3;
    fn neg(self) -> Vec3 {
        Vec3::new(-self.x, -self.y, -self.z)
    }
}

/// Column-major 4x4 matrix (`cols[column][row]`), the layout WGSL expects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    pub cols: [[f32; 4]; 4],
}

impl Mat4 {
    pub const IDENTITY: Mat4 = Mat4 {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    /// `self * rhs` (rhs is applied first).
    pub fn multiply(&self, rhs: &Mat4) -> Mat4 {
        let mut out = [[0.0f32; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                let mut s = 0.0;
                for k in 0..4 {
                    s += self.cols[k][r] * rhs.cols[c][k];
                }
                out[c][r] = s;
            }
        }
        Mat4 { cols: out }
    }

    /// Transform a point (w = 1); returns homogeneous clip coordinates.
    pub fn transform(&self, p: Vec3) -> [f32; 4] {
        let v = [p.x, p.y, p.z, 1.0];
        let mut o = [0.0f32; 4];
        for r in 0..4 {
            for k in 0..4 {
                o[r] += self.cols[k][r] * v[k];
            }
        }
        o
    }

    /// Right-handed perspective projection with depth range 0..1 (wgpu/Metal/D3D/Vulkan).
    pub fn perspective(fovy_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let f = 1.0 / (fovy_rad * 0.5).tan();
        Mat4 {
            cols: [
                [f / aspect, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, far / (near - far), -1.0],
                [0.0, 0.0, (near * far) / (near - far), 0.0],
            ],
        }
    }

    /// Right-handed view matrix looking from `eye` toward `target`.
    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
        let f = (target - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Mat4 {
            cols: [
                [s.x, u.x, -f.x, 0.0],
                [s.y, u.y, -f.y, 0.0],
                [s.z, u.z, -f.z, 0.0],
                [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
            ],
        }
    }
}

// ───────────────────────────── mesh ─────────────────────────────

/// Position + normal; `#[repr(C)]` with no padding (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Mesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Axis-aligned bounds `(min, max)`, or `None` for an empty mesh.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let first = self.vertices.first()?;
        let mut min = Vec3::from_array(first.position);
        let mut max = min;
        for v in &self.vertices {
            let p = v.position;
            min = Vec3::new(min.x.min(p[0]), min.y.min(p[1]), min.z.min(p[2]));
            max = Vec3::new(max.x.max(p[0]), max.y.max(p[1]), max.z.max(p[2]));
        }
        Some((min, max))
    }

    /// Center the mesh at the origin and scale it so its largest extent is 2
    /// (i.e. it fits in the [-1, 1] cube). Lets any model frame nicely.
    pub fn normalize_to_unit(&mut self) {
        let Some((min, max)) = self.bounds() else {
            return;
        };
        let center = (min + max) * 0.5;
        let ext = max - min;
        let largest = ext.x.max(ext.y).max(ext.z);
        let scale = if largest > 1e-12 { 2.0 / largest } else { 1.0 };
        for v in &mut self.vertices {
            v.position[0] = (v.position[0] - center.x) * scale;
            v.position[1] = (v.position[1] - center.y) * scale;
            v.position[2] = (v.position[2] - center.z) * scale;
        }
    }

    /// Replace all normals with smooth, area-weighted vertex normals.
    pub fn recompute_normals(&mut self) {
        let mut acc = vec![Vec3::ZERO; self.vertices.len()];
        for tri in self.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let pa = Vec3::from_array(self.vertices[a].position);
            let pb = Vec3::from_array(self.vertices[b].position);
            let pc = Vec3::from_array(self.vertices[c].position);
            // Cross product length is twice the triangle area => area weighting.
            let n = (pb - pa).cross(pc - pa);
            acc[a] = acc[a] + n;
            acc[b] = acc[b] + n;
            acc[c] = acc[c] + n;
        }
        for (v, n) in self.vertices.iter_mut().zip(acc) {
            let n = n.normalize();
            v.normal = if n == Vec3::ZERO { [0.0, 1.0, 0.0] } else { [n.x, n.y, n.z] };
        }
    }
}

/// A torus around the Y axis with analytic normals and outward CCW winding.
pub fn torus(major: f32, minor: f32, segments: u32, sides: u32) -> Mesh {
    let segments = segments.max(3);
    let sides = sides.max(3);
    let mut mesh = Mesh::default();
    for i in 0..=segments {
        let u = i as f32 / segments as f32 * std::f32::consts::TAU;
        let (su, cu) = u.sin_cos();
        for j in 0..=sides {
            let v = j as f32 / sides as f32 * std::f32::consts::TAU;
            let (sv, cv) = v.sin_cos();
            let ring = major + minor * cv;
            mesh.vertices.push(Vertex {
                position: [ring * cu, minor * sv, ring * su],
                normal: [cv * cu, sv, cv * su],
            });
        }
    }
    let stride = sides + 1;
    for i in 0..segments {
        for j in 0..sides {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = b + 1;
            let d = a + 1;
            mesh.indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }
    mesh
}

// ───────────────────────────── OBJ ─────────────────────────────

#[derive(Debug, PartialEq)]
pub enum ObjError {
    Parse { line: usize, message: String },
    NoGeometry,
}

impl fmt::Display for ObjError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ObjError::Parse { line, message } => write!(f, "OBJ parse error on line {line}: {message}"),
            ObjError::NoGeometry => write!(f, "OBJ file contains no faces"),
        }
    }
}

impl std::error::Error for ObjError {}

fn parse_error(line: usize, message: impl Into<String>) -> ObjError {
    ObjError::Parse { line, message: message.into() }
}

fn parse_vec3<'a>(mut parts: impl Iterator<Item = &'a str>, line: usize) -> Result<[f32; 3], ObjError> {
    let mut out = [0.0f32; 3];
    for slot in &mut out {
        let tok = parts.next().ok_or_else(|| parse_error(line, "expected three numbers"))?;
        *slot = tok
            .parse::<f32>()
            .map_err(|_| parse_error(line, format!("invalid number '{tok}'")))?;
    }
    Ok(out)
}

/// Resolve a 1-based (or negative, relative-to-end) OBJ index to a 0-based one.
fn resolve_index(s: &str, count: usize, line: usize) -> Result<usize, ObjError> {
    let i: i64 = s.parse().map_err(|_| parse_error(line, format!("invalid index '{s}'")))?;
    let resolved = if i > 0 {
        i - 1
    } else if i < 0 {
        count as i64 + i
    } else {
        return Err(parse_error(line, "index 0 is not valid in OBJ"));
    };
    if resolved < 0 || resolved as usize >= count {
        return Err(parse_error(line, format!("index {i} is out of range ({count} available)")));
    }
    Ok(resolved as usize)
}

/// Parse one face corner: `p`, `p/t`, `p//n` or `p/t/n`.
fn parse_corner(tok: &str, pos_count: usize, norm_count: usize, line: usize) -> Result<(usize, Option<usize>), ObjError> {
    let mut it = tok.split('/');
    let p = resolve_index(it.next().unwrap_or(""), pos_count, line)?;
    let _texcoord = it.next(); // texture coordinates are not used by this viewer
    let n = match it.next() {
        Some(s) if !s.is_empty() => Some(resolve_index(s, norm_count, line)?),
        _ => None,
    };
    Ok((p, n))
}

/// Parse Wavefront OBJ text. Supports `v`, `vn`, `f` (any polygon, fan
/// triangulated, negative indices). Other directives are ignored. If any face
/// corner lacks a normal, smooth normals are computed for the whole mesh.
pub fn parse_obj(src: &str) -> Result<Mesh, ObjError> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut mesh = Mesh::default();
    let mut lookup: HashMap<(usize, Option<usize>), u32> = HashMap::new();
    let mut missing_normals = false;

    for (i, raw) in src.lines().enumerate() {
        let line_no = i + 1;
        let line = raw.split('#').next().unwrap_or("").trim();
        let mut parts = line.split_whitespace();
        let Some(kind) = parts.next() else {
            continue;
        };
        match kind {
            "v" => positions.push(parse_vec3(parts, line_no)?),
            "vn" => normals.push(parse_vec3(parts, line_no)?),
            "f" => {
                let mut corners: Vec<u32> = Vec::new();
                for tok in parts {
                    let key = parse_corner(tok, positions.len(), normals.len(), line_no)?;
                    let idx = match lookup.get(&key) {
                        Some(&existing) => existing,
                        None => {
                            let normal = match key.1 {
                                Some(n) => normals[n],
                                None => {
                                    missing_normals = true;
                                    [0.0, 0.0, 0.0]
                                }
                            };
                            let new_index = mesh.vertices.len() as u32;
                            mesh.vertices.push(Vertex { position: positions[key.0], normal });
                            lookup.insert(key, new_index);
                            new_index
                        }
                    };
                    corners.push(idx);
                }
                if corners.len() < 3 {
                    return Err(parse_error(line_no, "a face needs at least 3 vertices"));
                }
                for k in 1..corners.len() - 1 {
                    mesh.indices.extend_from_slice(&[corners[0], corners[k], corners[k + 1]]);
                }
            }
            _ => {}
        }
    }

    if mesh.indices.is_empty() {
        return Err(ObjError::NoGeometry);
    }
    if missing_normals {
        mesh.recompute_normals();
    }
    Ok(mesh)
}

// ───────────────────────────── camera ─────────────────────────────

const PITCH_LIMIT: f32 = 1.5;
const MIN_DISTANCE: f32 = 0.2;
const MAX_DISTANCE: f32 = 50.0;
const ORBIT_RADIANS_PER_PIXEL: f32 = 0.008;

#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub fovy: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        OrbitCamera {
            target: Vec3::ZERO,
            distance: 4.0,
            yaw: 0.6,
            pitch: 0.4,
            fovy: 45f32.to_radians(),
            near: 0.05,
            far: 200.0,
        }
    }
}

impl OrbitCamera {
    pub fn eye(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + Vec3::new(cp * sy, sp, cp * cy) * self.distance
    }

    /// Rotate around the target by a mouse drag in pixels.
    pub fn orbit(&mut self, dx_px: f32, dy_px: f32) {
        self.yaw -= dx_px * ORBIT_RADIANS_PER_PIXEL;
        self.pitch = (self.pitch + dy_px * ORBIT_RADIANS_PER_PIXEL).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    /// Exponential zoom; positive `steps` moves closer.
    pub fn zoom(&mut self, steps: f32) {
        self.distance = (self.distance * (-steps * 0.12).exp()).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    /// Slide the target in the view plane so the scene follows the cursor.
    pub fn pan(&mut self, dx_px: f32, dy_px: f32, viewport_height_px: f32) {
        let forward = (self.target - self.eye()).normalize();
        let right = forward.cross(Vec3::new(0.0, 1.0, 0.0)).normalize();
        let up = right.cross(forward);
        let world_per_px = 2.0 * self.distance * (self.fovy * 0.5).tan() / viewport_height_px.max(1.0);
        self.target = self.target - right * (dx_px * world_per_px) + up * (dy_px * world_per_px);
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = Mat4::look_at(self.eye(), self.target, Vec3::new(0.0, 1.0, 0.0));
        let proj = Mat4::perspective(self.fovy, aspect, self.near, self.far);
        proj.multiply(&view)
    }
}

// ───────────────────────────── tests ─────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn identity_is_neutral() {
        let m = Mat4::look_at(Vec3::new(1.0, 2.0, 3.0), Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(m.multiply(&Mat4::IDENTITY), m);
        assert_eq!(Mat4::IDENTITY.multiply(&m), m);
    }

    #[test]
    fn look_at_moves_eye_to_origin_and_target_down_negative_z() {
        let eye = Vec3::new(3.0, 2.0, 5.0);
        let view = Mat4::look_at(eye, Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0));
        let e = view.transform(eye);
        assert!(approx(e[0], 0.0) && approx(e[1], 0.0) && approx(e[2], 0.0));
        let t = view.transform(Vec3::ZERO);
        assert!(approx(t[0], 0.0) && approx(t[1], 0.0));
        assert!(approx(t[2], -eye.length()));
    }

    #[test]
    fn perspective_maps_near_to_zero_and_far_to_one() {
        let p = Mat4::perspective(1.0, 1.5, 0.1, 100.0);
        let n = p.transform(Vec3::new(0.0, 0.0, -0.1));
        let f = p.transform(Vec3::new(0.0, 0.0, -100.0));
        assert!(approx(n[2] / n[3], 0.0));
        assert!(approx(f[2] / f[3], 1.0));
    }

    #[test]
    fn obj_quad_becomes_two_triangles_with_computed_normals() {
        let src = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";
        let mesh = parse_obj(src).unwrap();
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.triangle_count(), 2);
        for v in &mesh.vertices {
            assert!(approx(v.normal[2], 1.0), "normal was {:?}", v.normal);
        }
    }

    #[test]
    fn obj_uses_explicit_normals_and_dedupes_corners() {
        let src = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 -1\nf 1//1 2//1 3//1\nf 1//1 3//1 2//1\n";
        let mesh = parse_obj(src).unwrap();
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.triangle_count(), 2);
        assert_eq!(mesh.vertices[0].normal, [0.0, 0.0, -1.0]);
    }

    #[test]
    fn obj_supports_negative_indices_texcoords_and_comments() {
        let src = "# a triangle\nv 0 0 0\nv 1 0 0\nv 0 1 0 # trailing\nvt 0 0\nusemtl x\nf -3/1 -2/1 -1/1\n";
        let mesh = parse_obj(src).unwrap();
        assert_eq!(mesh.triangle_count(), 1);
        assert_eq!(mesh.vertices[2].position, [0.0, 1.0, 0.0]);
    }

    #[test]
    fn obj_reports_errors() {
        assert_eq!(parse_obj("v 0 0 0\n"), Err(ObjError::NoGeometry));
        assert!(matches!(
            parse_obj("v 0 0 0\nv 1 0 0\nf 1 2\n"),
            Err(ObjError::Parse { line: 3, .. })
        ));
        assert!(matches!(
            parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n"),
            Err(ObjError::Parse { line: 4, .. })
        ));
        assert!(matches!(parse_obj("v 0 zero 0\n"), Err(ObjError::Parse { line: 1, .. })));
        assert!(matches!(
            parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n"),
            Err(ObjError::Parse { line: 4, .. })
        ));
    }

    #[test]
    fn normalize_to_unit_centers_and_fits() {
        let src = "v 10 10 10\nv 14 10 10\nv 10 12 10\nf 1 2 3\n";
        let mut mesh = parse_obj(src).unwrap();
        mesh.normalize_to_unit();
        let (min, max) = mesh.bounds().unwrap();
        let center = (min + max) * 0.5;
        assert!(center.length() < 1e-4);
        let ext = max - min;
        assert!(approx(ext.x.max(ext.y).max(ext.z), 2.0));
    }

    #[test]
    fn torus_is_well_formed_and_wound_outward() {
        let mesh = torus(1.0, 0.35, 24, 12);
        assert_eq!(mesh.vertices.len(), 25 * 13);
        assert_eq!(mesh.triangle_count(), 24 * 12 * 2);
        assert!(mesh.indices.iter().all(|&i| (i as usize) < mesh.vertices.len()));
        for tri in mesh.indices.chunks_exact(3) {
            let v: Vec<&Vertex> = tri.iter().map(|&i| &mesh.vertices[i as usize]).collect();
            let p: Vec<Vec3> = v.iter().map(|v| Vec3::from_array(v.position)).collect();
            let geometric = (p[1] - p[0]).cross(p[2] - p[0]);
            let avg = Vec3::from_array(v[0].normal) + Vec3::from_array(v[1].normal) + Vec3::from_array(v[2].normal);
            assert!(geometric.dot(avg) > 0.0, "triangle {:?} is wound inward", tri);
        }
    }

    #[test]
    fn camera_eye_is_at_orbit_distance() {
        let cam = OrbitCamera::default();
        assert!(approx((cam.eye() - cam.target).length(), cam.distance));
    }

    #[test]
    fn camera_pitch_and_zoom_are_clamped() {
        let mut cam = OrbitCamera::default();
        cam.orbit(0.0, 1.0e6);
        assert!(cam.pitch <= PITCH_LIMIT + 1e-6);
        cam.orbit(0.0, -1.0e7);
        assert!(cam.pitch >= -PITCH_LIMIT - 1e-6);
        cam.zoom(1.0e4);
        assert!(approx(cam.distance, MIN_DISTANCE));
        cam.zoom(-1.0e4);
        assert!(approx(cam.distance, MAX_DISTANCE));
    }

    #[test]
    fn camera_keeps_target_at_screen_center() {
        let cam = OrbitCamera::default();
        let c = cam.view_proj(1.6).transform(cam.target);
        assert!(approx(c[0] / c[3], 0.0));
        assert!(approx(c[1] / c[3], 0.0));
        let depth = c[2] / c[3];
        assert!(c[3] > 0.0 && depth > 0.0 && depth < 1.0);
    }

    #[test]
    fn camera_pan_moves_in_the_view_plane() {
        let mut cam = OrbitCamera::default();
        let forward = (cam.target - cam.eye()).normalize();
        let before = cam.target;
        cam.pan(100.0, 40.0, 800.0);
        let delta = cam.target - before;
        assert!(delta.length() > 1e-3);
        assert!(delta.dot(forward).abs() < 1e-4);
    }
}
