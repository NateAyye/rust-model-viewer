struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    // x: 1.0 = flat shading, 0.0 = smooth shading
    flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip = u.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.normal = in.normal;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Derivatives must be taken in uniform control flow, so compute first, select after.
    let flat_n = normalize(cross(dpdx(in.world_pos), dpdy(in.world_pos)));
    var n = select(normalize(in.normal), flat_n, u.flags.x > 0.5);

    let v = normalize(u.camera_pos.xyz - in.world_pos);
    // Always shade the side facing the camera (handles flipped normals / open meshes).
    if (dot(n, v) < 0.0) {
        n = -n;
    }

    let key_dir = normalize(vec3<f32>(0.5, 0.8, 0.6));
    let key = max(dot(n, key_dir), 0.0);
    let headlight = max(dot(n, v), 0.0);
    let h = normalize(key_dir + v);
    let spec = pow(max(dot(n, h), 0.0), 48.0) * 0.25;

    let base = vec3<f32>(0.78, 0.80, 0.85);
    let color = base * (0.12 + 0.7 * key + 0.3 * headlight) + vec3<f32>(spec);
    return vec4<f32>(color, 1.0);
}
