// Copies `count` u32 values (< 2^24) from src[off..] for readback:
//   TEX      into pixel (i, 0) of a canvas texture: r, g, b = bits 0-7, 8-15, 16-23; alpha 255
//   default  into dst[i] (a storage buffer that is then copied to a mappable one)

struct Params {
    off: u32,
    count: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> src: array<u32>;
#ifdef TEX
@group(0) @binding(2) var tex: texture_storage_2d<rgba8unorm, write>;
#else
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
#endif

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.count) {
        return;
    }
    let v = src[P.off + i];
#ifdef TEX
    let c = vec4<f32>(f32(v & 255u), f32((v >> 8u) & 255u), f32((v >> 16u) & 255u), 255.0) / 255.0;
    textureStore(tex, vec2<i32>(i32(i), 0), c);
#else
    dst[i] = v;
#endif
}
