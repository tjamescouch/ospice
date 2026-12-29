// sel2metal: WGSL compute kernels, float32 (webgpu-f32)
fn s_finite(a : f32) -> bool { return abs(a) <= 3.4028234e38; }
fn s_max(a : f32, b : f32) -> f32 { return select(b, a, a >= b); }
fn s_min(a : f32, b : f32) -> f32 { return select(b, a, a <= b); }
fn s_mod(a : f32, b : f32) -> f32 { return a - b * floor(a / b); }
fn rng_next(a : f32, b : f32) -> u32 {
  var s = u32(a) + bitcast<u32>(i32(b));
  s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
  return s;
}
fn s_rng_hi(a : f32, b : f32) -> f32 { return f32(rng_next(a, b) & 0xFFFF0000u); }
fn s_rng_lo(a : f32, b : f32) -> f32 { return f32(rng_next(a, b) & 0xFFFFu); }
fn s_rng_mod(a : f32, b : f32) -> f32 {
  let m = u32(b);
  if (a >= 0.0) { return f32(u32(a) % m); }
  let r = u32(-a) % m;
  return f32(select(m - r, 0u, r == 0u));
}
fn s_erf(a : f32) -> f32 {
  let sg = select(-1.0, 1.0, a >= 0.0);
  let x = abs(a);
  if (x >= 4.0) { return sg; }
  let t = 1.0 / (1.0 + 0.3275911 * x);
  let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return sg * (1.0 - poly * exp(-x * x));
}
fn s_sigmoid(a : f32) -> f32 {
  if (a >= 0.0) { return 1.0 / (1.0 + exp(-a)); }
  let e = exp(a);
  return e / (1.0 + e);
}
fn s_log1p(a : f32) -> f32 {
  if (abs(a) < 0.05) {
    return a * (1.0 + a * (-0.5 + a * (0.33333334 + a * (-0.25 + a * (0.2 - a * 0.16666667)))));
  }
  return log(1.0 + a);
}
fn s_expm1(a : f32) -> f32 {
  if (abs(a) < 0.05) {
    return a * (1.0 + a * (0.5 + a * (0.16666667 + a * (0.041666668 + a * 0.008333334))));
  }
  return exp(a) - 1.0;
}
fn s_softplus(a : f32) -> f32 { return max(a, 0.0) + s_log1p(exp(-abs(a))); }
fn s_pow(a : f32, b : f32) -> f32 {
  if (b == 2.0) { return a * a; }
  if (b == 1.0) { return a; }
  if (b == 0.0) { return 1.0; }
  if (a < 0.0 && floor(b) == b) {
    let p = pow(-a, b);
    if (floor(b * 0.5) * 2.0 != b) { return -p; }
    return p;
  }
  return pow(a, b);
}

@group(0) @binding(0) var<storage, read> k_g0_n6_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n6_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n6(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n6_out[gid] = k_g0_n6_in0[(o * 4u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n11_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n11_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n11(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n11_out[gid] = k_g0_n11_in0[(o * 4u + 3u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n23_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n23_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n23(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n23_out[gid] = k_g0_n23_in0[(o * 4u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n27_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n27_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n27_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n27_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n27_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n27_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n27_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n27_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n27(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n27_in0[gid];
  var ix5 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v6 = k_g0_n27_in1[ix5];
  let v7 = k_g0_n27_in2[gid];
  var v3 : f32;
  { let a = v6; let b = v7; v3 = a * b; }
  var ix11 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v12 = k_g0_n27_in3[ix11];
  var ix16 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v17 = k_g0_n27_in4[ix16];
  let v19 = k_g0_n27_in5[gid];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v22 = k_g0_n27_in1[ix21];
  var v18 : f32;
  { let a = v19; let b = v22; v18 = a + b; }
  var v14 : f32;
  { let a = v17; let b = v18; v14 = a * b; }
  var v13 : f32;
  { let x = v14; v13 = sin(x); }
  var v9 : f32;
  { let a = v12; let b = v13; v9 = a * b; }
  let v23 = k_g0_n27_in6[gid];
  var v8 : f32;
  { let a = v9; let b = v23; v8 = a - b; }
  var v2 : f32;
  { let a = v3; let b = v8; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n27_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n36_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n36_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n36_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n36_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n36_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n36_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n36(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n36_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n36_in1[ix4];
  var ix9 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v10 = k_g0_n36_in2[ix9];
  let v11 = k_g0_n36_in3[gid];
  var v7 : f32;
  { let a = v10; let b = v11; v7 = a * b; }
  let v12 = k_g0_n36_in4[gid];
  var v6 : f32;
  { let a = v7; let b = v12; v6 = a * b; }
  var v2 : f32;
  { let a = v5; let b = v6; v2 = a + b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a / b; }
  k_g0_n36_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n42_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n42_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n42(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n42_out[gid] = k_g0_n42_in0[(o * 4u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n49_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n49_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n49(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n49_out[gid] = k_g0_n49_in0[(o * 4u + 2u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n57_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n57_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n57_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n57_in3 : array<f32>;
@group(0) @binding(4) var<storage, read_write> k_g0_n57_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n57(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 4096u) { return; }
  var ix1 : u32 = 0u;
  {
    var rem : u32 = gid;
    ix1 += (rem / 2048u) * 1u;
    rem = rem % 2048u;
    ix1 += (rem / 1u) * 2u;
    rem = rem % 1u;
  }
  var ix5 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix5 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  var ix8 : u32 = 0u;
  {
    var rem : u32 = ix5;
    rem = rem % 1u;
  }
  let v9 = k_g0_n57_in0[ix8];
  let v10 = k_g0_n57_in1[ix5];
  var v6 : f32;
  { let a = v9; let b = v10; v6 = a - b; }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix12 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v13 = k_g0_n57_in2[ix12];
  var v3 : f32;
  { let a = v6; let b = v13; v3 = a * b; }
  var ix16 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix16 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  let v17 = k_g0_n57_in1[ix16];
  var ix19 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix19 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v20 = k_g0_n57_in3[ix19];
  var v14 : f32;
  { let a = v17; let b = v20; v14 = a * b; }
  var v2 : f32;
  { let a = v3; let b = v14; v2 = a + b; }
  k_g0_n57_out[gid] = v2;
}

@group(0) @binding(0) var<storage, read> k_g0_n69_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n69_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n69(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n69_out[gid] = k_g0_n69_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n75_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n75_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n75_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n75(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n75_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n75_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n75_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n77_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n77_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n77(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n77_out[gid] = k_g0_n77_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n79_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n79_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n79(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n79_out[gid] = k_g0_n79_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n81_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n81_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n81_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n81(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n81_in0[gid];
  let v2 = k_g0_n81_in1[gid];
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a - b; }
  k_g0_n81_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n85_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n85_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n85_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n85(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n85_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n85_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n85_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n90_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n90_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n90_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n90(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n90_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n90_in1[ix4];
  var v1 : f32;
  { let a = v2; let b = v5; v1 = s_min(a, b); }
  var v0 : f32;
  { let x = v1; v0 = exp(x); }
  k_g0_n90_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n96_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n96_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n96_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n96(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n96_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n96_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a - b; }
  k_g0_n96_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n106_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n106_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n106_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n106(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n106_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n106_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n106_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n113_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n113_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n113_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n113_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n113_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n113_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n113(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n113_in0[gid];
  let v5 = k_g0_n113_in1[gid];
  var ix7 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v8 = k_g0_n113_in2[ix7];
  var v4 : f32;
  { let a = v5; let b = v8; v4 = select(0.0, 1.0, a < b); }
  let v10 = k_g0_n113_in3[gid];
  let v12 = k_g0_n113_in1[gid];
  var ix14 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v15 = k_g0_n113_in2[ix14];
  var v11 : f32;
  { let a = v12; let b = v15; v11 = select(0.0, 1.0, a == b); }
  var v9 : f32;
  { let a = v10; let b = v11; v9 = a * b; }
  var v3 : f32;
  { let a = v4; let b = v9; v3 = a + b; }
  let v16 = k_g0_n113_in4[gid];
  var v2 : f32;
  { let a = v3; let b = v16; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n113_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n123_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n123_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n123_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n123_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n123_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n123_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n123_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n123(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n123_in0[gid];
  let v4 = k_g0_n123_in1[gid];
  let v7 = k_g0_n123_in2[gid];
  var ix9 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v10 = k_g0_n123_in3[ix9];
  var v6 : f32;
  { let a = v7; let b = v10; v6 = select(0.0, 1.0, a < b); }
  let v12 = k_g0_n123_in4[gid];
  var ix15 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v16 = k_g0_n123_in3[ix15];
  let v17 = k_g0_n123_in2[gid];
  var v13 : f32;
  { let a = v16; let b = v17; v13 = select(0.0, 1.0, a == b); }
  var v11 : f32;
  { let a = v12; let b = v13; v11 = a * b; }
  var v5 : f32;
  { let a = v6; let b = v11; v5 = a + b; }
  var v3 : f32;
  { let a = v4; let b = v5; v3 = a - b; }
  let v18 = k_g0_n123_in5[gid];
  var v2 : f32;
  { let a = v3; let b = v18; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n123_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n126_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n126_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n126_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n126_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n126_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n126_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n126_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n126_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n126(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n126_in0[gid];
  let v5 = k_g0_n126_in1[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n126_in2[ix8];
  var ix12 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v13 = k_g0_n126_in3[ix12];
  let v14 = k_g0_n126_in4[gid];
  var v10 : f32;
  { let a = v13; let b = v14; v10 = s_max(a, b); }
  var v6 : f32;
  { let a = v9; let b = v10; v6 = a + b; }
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a * b; }
  let v15 = k_g0_n126_in5[gid];
  var v3 : f32;
  { let a = v4; let b = v15; v3 = a + b; }
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a * b; }
  var ix17 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v18 = k_g0_n126_in6[ix17];
  var v0 : f32;
  { let a = v1; let b = v18; v0 = a + b; }
  k_g0_n126_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n127_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n127_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n127_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n127_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n127(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n127_in0[gid];
  let v3 = k_g0_n127_in1[gid];
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a + b; }
  let v4 = k_g0_n127_in2[gid];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a + b; }
  k_g0_n127_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n130_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n130_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n130_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n130(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n130_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n130_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n130_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n131_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n131_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n131(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n131_out[gid] = k_g0_n131_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n133_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n133_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n133(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n133_out[gid] = k_g0_n133_in0[(o * 4u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n140_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n140_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n140_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n140(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n140_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n140_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n140_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n163_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n163_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n163_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n163_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n163_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n163_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n163_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n163_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n163(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n163_in0[gid];
  let v6 = k_g0_n163_in1[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n163_in2[ix8];
  var v5 : f32;
  { let a = v6; let b = v9; v5 = s_min(a, b); }
  var v4 : f32;
  { let x = v5; v4 = exp(x); }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v13 = k_g0_n163_in3[ix12];
  var ix16 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v17 = k_g0_n163_in4[ix16];
  let v19 = k_g0_n163_in1[gid];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v22 = k_g0_n163_in5[ix21];
  var v18 : f32;
  { let a = v19; let b = v22; v18 = a - b; }
  var v14 : f32;
  { let a = v17; let b = v18; v14 = s_max(a, b); }
  var v10 : f32;
  { let a = v13; let b = v14; v10 = a + b; }
  var v3 : f32;
  { let a = v4; let b = v10; v3 = a * b; }
  var ix24 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v25 = k_g0_n163_in6[ix24];
  var v2 : f32;
  { let a = v3; let b = v25; v2 = a - b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n163_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n167_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n167_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n167_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n167_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n167(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n167_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n167_in1[ix4];
  let v6 = k_g0_n167_in2[gid];
  var v2 : f32;
  { let a = v5; let b = v6; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n167_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n168_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n168_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n168_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n168_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n168_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n168_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n168(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v3 = k_g0_n168_in0[gid];
  let v5 = k_g0_n168_in1[gid];
  let v6 = k_g0_n168_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a - b; }
  var v2 : f32;
  { let a = v3; let b = v4; v2 = a * b; }
  let v7 = k_g0_n168_in3[gid];
  var v1 : f32;
  { let a = v2; let b = v7; v1 = a - b; }
  let v8 = k_g0_n168_in4[gid];
  var v0 : f32;
  { let a = v1; let b = v8; v0 = a + b; }
  k_g0_n168_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n170_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n170_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n170(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n170_out[gid] = k_g0_n170_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n172_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n172_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n172(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n172_out[gid] = k_g0_n172_in0[(o * 4u + 2u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n176_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n176_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n176(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n176_out[gid] = k_g0_n176_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n180_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n180_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n180_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n180_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n180_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n180_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n180_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n180(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v3 = k_g0_n180_in0[gid];
  let v5 = k_g0_n180_in1[gid];
  let v6 = k_g0_n180_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a - b; }
  var v2 : f32;
  { let a = v3; let b = v4; v2 = a * b; }
  let v8 = k_g0_n180_in3[gid];
  let v9 = k_g0_n180_in4[gid];
  var v7 : f32;
  { let a = v8; let b = v9; v7 = a * b; }
  var v1 : f32;
  { let a = v2; let b = v7; v1 = a + b; }
  let v10 = k_g0_n180_in5[gid];
  var v0 : f32;
  { let a = v1; let b = v10; v0 = a - b; }
  k_g0_n180_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n183_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n183_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n183_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n183(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n183_in0[gid];
  let v2 = k_g0_n183_in1[gid];
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n183_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n186_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n186_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n186_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n186_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n186(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n186_in0[gid];
  let v3 = k_g0_n186_in1[gid];
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a * b; }
  let v5 = k_g0_n186_in2[gid];
  let v6 = k_g0_n186_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a - b; }
  k_g0_n186_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n193_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n193_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n193_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n193_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n193_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n193_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n193_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n193_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n193(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  var ix2 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v3 = k_g0_n193_in0[ix2];
  var ix6 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v7 = k_g0_n193_in1[ix6];
  let v11 = k_g0_n193_in2[gid];
  let v12 = k_g0_n193_in3[gid];
  var v10 : f32;
  { let a = v11; let b = v12; v10 = a * b; }
  let v14 = k_g0_n193_in4[gid];
  let v15 = k_g0_n193_in5[gid];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a * b; }
  var v9 : f32;
  { let a = v10; let b = v13; v9 = a + b; }
  let v16 = k_g0_n193_in6[gid];
  var v8 : f32;
  { let a = v9; let b = v16; v8 = a / b; }
  var v4 : f32;
  { let a = v7; let b = v8; v4 = s_min(a, b); }
  var v0 : f32;
  { let a = v3; let b = v4; v0 = s_max(a, b); }
  k_g0_n193_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n200_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n200_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n200(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n200_out[gid] = k_g0_n200_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n213_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n213_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n213_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n213_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n213_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n213_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n213_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n213_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n213(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  var ix2 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v3 = k_g0_n213_in0[ix2];
  var ix6 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v7 = k_g0_n213_in1[ix6];
  let v11 = k_g0_n213_in2[gid];
  let v12 = k_g0_n213_in3[gid];
  var v10 : f32;
  { let a = v11; let b = v12; v10 = a * b; }
  let v14 = k_g0_n213_in4[gid];
  let v15 = k_g0_n213_in5[gid];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a * b; }
  var v9 : f32;
  { let a = v10; let b = v13; v9 = a + b; }
  let v16 = k_g0_n213_in6[gid];
  var v8 : f32;
  { let a = v9; let b = v16; v8 = a / b; }
  var v4 : f32;
  { let a = v7; let b = v8; v4 = s_min(a, b); }
  var v0 : f32;
  { let a = v3; let b = v4; v0 = s_max(a, b); }
  k_g0_n213_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n221_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n221_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n221_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n221_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n221_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n221_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n221_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n221(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 4096u) { return; }
  var ix1 : u32 = 0u;
  {
    var rem : u32 = gid;
    ix1 += (rem / 2048u) * 1u;
    rem = rem % 2048u;
    ix1 += (rem / 1u) * 2u;
    rem = rem % 1u;
  }
  var ix5 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix5 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  var ix8 : u32 = 0u;
  {
    var rem : u32 = ix5;
    rem = rem % 1u;
  }
  let v9 = k_g0_n221_in0[ix8];
  let v10 = k_g0_n221_in1[ix5];
  var v6 : f32;
  { let a = v9; let b = v10; v6 = a - b; }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix12 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v14 = k_g0_n221_in2[ix12];
  let v15 = k_g0_n221_in3[ix12];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a - b; }
  var v3 : f32;
  { let a = v6; let b = v13; v3 = a * b; }
  var ix18 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix18 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  let v19 = k_g0_n221_in1[ix18];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix21 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v23 = k_g0_n221_in4[ix21];
  let v24 = k_g0_n221_in5[ix21];
  var v22 : f32;
  { let a = v23; let b = v24; v22 = a - b; }
  var v16 : f32;
  { let a = v19; let b = v22; v16 = a * b; }
  var v2 : f32;
  { let a = v3; let b = v16; v2 = a + b; }
  k_g0_n221_out[gid] = v2;
}

@group(0) @binding(0) var<storage, read> k_g0_n227_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n227_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n227(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n227_out[gid] = k_g0_n227_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n233_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n233_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n233_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n233(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n233_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n233_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n233_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n235_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n235_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n235(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n235_out[gid] = k_g0_n235_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n237_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n237_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n237(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n237_out[gid] = k_g0_n237_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n239_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n239_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n239_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n239(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n239_in0[gid];
  let v2 = k_g0_n239_in1[gid];
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a - b; }
  k_g0_n239_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n243_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n243_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n243_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n243(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n243_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n243_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n243_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n248_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n248_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n248_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n248(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n248_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n248_in1[ix4];
  var v1 : f32;
  { let a = v2; let b = v5; v1 = s_min(a, b); }
  var v0 : f32;
  { let x = v1; v0 = exp(x); }
  k_g0_n248_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n254_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n254_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n254_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n254(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n254_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n254_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a - b; }
  k_g0_n254_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n264_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n264_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n264_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n264(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n264_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n264_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n264_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n271_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n271_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n271_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n271_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n271_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n271_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n271(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n271_in0[gid];
  let v5 = k_g0_n271_in1[gid];
  var ix7 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v8 = k_g0_n271_in2[ix7];
  var v4 : f32;
  { let a = v5; let b = v8; v4 = select(0.0, 1.0, a < b); }
  let v10 = k_g0_n271_in3[gid];
  let v12 = k_g0_n271_in1[gid];
  var ix14 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v15 = k_g0_n271_in2[ix14];
  var v11 : f32;
  { let a = v12; let b = v15; v11 = select(0.0, 1.0, a == b); }
  var v9 : f32;
  { let a = v10; let b = v11; v9 = a * b; }
  var v3 : f32;
  { let a = v4; let b = v9; v3 = a + b; }
  let v16 = k_g0_n271_in4[gid];
  var v2 : f32;
  { let a = v3; let b = v16; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n271_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n281_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n281_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n281_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n281_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n281_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n281_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n281_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n281(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n281_in0[gid];
  let v4 = k_g0_n281_in1[gid];
  let v7 = k_g0_n281_in2[gid];
  var ix9 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v10 = k_g0_n281_in3[ix9];
  var v6 : f32;
  { let a = v7; let b = v10; v6 = select(0.0, 1.0, a < b); }
  let v12 = k_g0_n281_in4[gid];
  var ix15 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v16 = k_g0_n281_in3[ix15];
  let v17 = k_g0_n281_in2[gid];
  var v13 : f32;
  { let a = v16; let b = v17; v13 = select(0.0, 1.0, a == b); }
  var v11 : f32;
  { let a = v12; let b = v13; v11 = a * b; }
  var v5 : f32;
  { let a = v6; let b = v11; v5 = a + b; }
  var v3 : f32;
  { let a = v4; let b = v5; v3 = a - b; }
  let v18 = k_g0_n281_in5[gid];
  var v2 : f32;
  { let a = v3; let b = v18; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n281_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n284_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n284_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n284_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n284_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n284_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n284_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n284_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n284_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n284(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n284_in0[gid];
  let v5 = k_g0_n284_in1[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n284_in2[ix8];
  var ix12 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v13 = k_g0_n284_in3[ix12];
  let v14 = k_g0_n284_in4[gid];
  var v10 : f32;
  { let a = v13; let b = v14; v10 = s_max(a, b); }
  var v6 : f32;
  { let a = v9; let b = v10; v6 = a + b; }
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a * b; }
  let v15 = k_g0_n284_in5[gid];
  var v3 : f32;
  { let a = v4; let b = v15; v3 = a + b; }
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a * b; }
  var ix17 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v18 = k_g0_n284_in6[ix17];
  var v0 : f32;
  { let a = v1; let b = v18; v0 = a + b; }
  k_g0_n284_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n285_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n285_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n285_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n285_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n285(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n285_in0[gid];
  let v3 = k_g0_n285_in1[gid];
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a + b; }
  let v4 = k_g0_n285_in2[gid];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a + b; }
  k_g0_n285_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n288_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n288_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n288_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n288(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n288_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n288_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n288_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n289_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n289_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n289(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n289_out[gid] = k_g0_n289_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n291_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n291_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n291(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n291_out[gid] = k_g0_n291_in0[(o * 4u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n298_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n298_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n298_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n298(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n298_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n298_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n298_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n321_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n321_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n321_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n321_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n321_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n321_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n321_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n321_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n321(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n321_in0[gid];
  let v6 = k_g0_n321_in1[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n321_in2[ix8];
  var v5 : f32;
  { let a = v6; let b = v9; v5 = s_min(a, b); }
  var v4 : f32;
  { let x = v5; v4 = exp(x); }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v13 = k_g0_n321_in3[ix12];
  var ix16 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v17 = k_g0_n321_in4[ix16];
  let v19 = k_g0_n321_in1[gid];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v22 = k_g0_n321_in5[ix21];
  var v18 : f32;
  { let a = v19; let b = v22; v18 = a - b; }
  var v14 : f32;
  { let a = v17; let b = v18; v14 = s_max(a, b); }
  var v10 : f32;
  { let a = v13; let b = v14; v10 = a + b; }
  var v3 : f32;
  { let a = v4; let b = v10; v3 = a * b; }
  var ix24 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v25 = k_g0_n321_in6[ix24];
  var v2 : f32;
  { let a = v3; let b = v25; v2 = a - b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n321_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n325_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n325_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n325_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n325_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n325(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n325_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n325_in1[ix4];
  let v6 = k_g0_n325_in2[gid];
  var v2 : f32;
  { let a = v5; let b = v6; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n325_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n326_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n326_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n326_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n326_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n326_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n326_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n326(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v3 = k_g0_n326_in0[gid];
  let v5 = k_g0_n326_in1[gid];
  let v6 = k_g0_n326_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a - b; }
  var v2 : f32;
  { let a = v3; let b = v4; v2 = a * b; }
  let v7 = k_g0_n326_in3[gid];
  var v1 : f32;
  { let a = v2; let b = v7; v1 = a - b; }
  let v8 = k_g0_n326_in4[gid];
  var v0 : f32;
  { let a = v1; let b = v8; v0 = a + b; }
  k_g0_n326_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n328_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n328_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n328(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n328_out[gid] = k_g0_n328_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n330_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n330_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n330(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n330_out[gid] = k_g0_n330_in0[(o * 4u + 2u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n334_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n334_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n334(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n334_out[gid] = k_g0_n334_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n338_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n338_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n338_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n338_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n338_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n338_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n338_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n338(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v3 = k_g0_n338_in0[gid];
  let v5 = k_g0_n338_in1[gid];
  let v6 = k_g0_n338_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a - b; }
  var v2 : f32;
  { let a = v3; let b = v4; v2 = a * b; }
  let v8 = k_g0_n338_in3[gid];
  let v9 = k_g0_n338_in4[gid];
  var v7 : f32;
  { let a = v8; let b = v9; v7 = a * b; }
  var v1 : f32;
  { let a = v2; let b = v7; v1 = a + b; }
  let v10 = k_g0_n338_in5[gid];
  var v0 : f32;
  { let a = v1; let b = v10; v0 = a - b; }
  k_g0_n338_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n341_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n341_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n341_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n341(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n341_in0[gid];
  let v2 = k_g0_n341_in1[gid];
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n341_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n344_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n344_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n344_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n344_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n344(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n344_in0[gid];
  let v3 = k_g0_n344_in1[gid];
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a * b; }
  let v5 = k_g0_n344_in2[gid];
  let v6 = k_g0_n344_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a - b; }
  k_g0_n344_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n351_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n351_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n351_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n351_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n351_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n351_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n351_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n351_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n351(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  var ix2 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v3 = k_g0_n351_in0[ix2];
  var ix6 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v7 = k_g0_n351_in1[ix6];
  let v11 = k_g0_n351_in2[gid];
  let v12 = k_g0_n351_in3[gid];
  var v10 : f32;
  { let a = v11; let b = v12; v10 = a * b; }
  let v14 = k_g0_n351_in4[gid];
  let v15 = k_g0_n351_in5[gid];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a * b; }
  var v9 : f32;
  { let a = v10; let b = v13; v9 = a + b; }
  let v16 = k_g0_n351_in6[gid];
  var v8 : f32;
  { let a = v9; let b = v16; v8 = a / b; }
  var v4 : f32;
  { let a = v7; let b = v8; v4 = s_min(a, b); }
  var v0 : f32;
  { let a = v3; let b = v4; v0 = s_max(a, b); }
  k_g0_n351_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n358_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n358_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n358(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n358_out[gid] = k_g0_n358_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n371_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n371_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n371_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n371_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n371_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n371_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n371_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n371_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n371(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  var ix2 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v3 = k_g0_n371_in0[ix2];
  var ix6 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v7 = k_g0_n371_in1[ix6];
  let v11 = k_g0_n371_in2[gid];
  let v12 = k_g0_n371_in3[gid];
  var v10 : f32;
  { let a = v11; let b = v12; v10 = a * b; }
  let v14 = k_g0_n371_in4[gid];
  let v15 = k_g0_n371_in5[gid];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a * b; }
  var v9 : f32;
  { let a = v10; let b = v13; v9 = a + b; }
  let v16 = k_g0_n371_in6[gid];
  var v8 : f32;
  { let a = v9; let b = v16; v8 = a / b; }
  var v4 : f32;
  { let a = v7; let b = v8; v4 = s_min(a, b); }
  var v0 : f32;
  { let a = v3; let b = v4; v0 = s_max(a, b); }
  k_g0_n371_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n379_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n379_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n379_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n379_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n379_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n379_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n379_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n379(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 4096u) { return; }
  var ix1 : u32 = 0u;
  {
    var rem : u32 = gid;
    ix1 += (rem / 2048u) * 1u;
    rem = rem % 2048u;
    ix1 += (rem / 1u) * 2u;
    rem = rem % 1u;
  }
  var ix5 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix5 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  var ix8 : u32 = 0u;
  {
    var rem : u32 = ix5;
    rem = rem % 1u;
  }
  let v9 = k_g0_n379_in0[ix8];
  let v10 = k_g0_n379_in1[ix5];
  var v6 : f32;
  { let a = v9; let b = v10; v6 = a - b; }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix12 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v14 = k_g0_n379_in2[ix12];
  let v15 = k_g0_n379_in3[ix12];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a - b; }
  var v3 : f32;
  { let a = v6; let b = v13; v3 = a * b; }
  var ix18 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix18 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  let v19 = k_g0_n379_in1[ix18];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix21 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v23 = k_g0_n379_in4[ix21];
  let v24 = k_g0_n379_in5[ix21];
  var v22 : f32;
  { let a = v23; let b = v24; v22 = a - b; }
  var v16 : f32;
  { let a = v19; let b = v22; v16 = a * b; }
  var v2 : f32;
  { let a = v3; let b = v16; v2 = a + b; }
  k_g0_n379_out[gid] = v2;
}

@group(0) @binding(0) var<storage, read> k_g0_n385_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n385_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n385(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n385_out[gid] = k_g0_n385_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n391_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n391_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n391_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n391(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n391_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n391_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n391_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n393_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n393_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n393(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n393_out[gid] = k_g0_n393_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n395_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n395_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n395(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n395_out[gid] = k_g0_n395_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n397_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n397_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n397_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n397(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n397_in0[gid];
  let v2 = k_g0_n397_in1[gid];
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a - b; }
  k_g0_n397_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n401_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n401_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n401_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n401(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n401_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n401_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n401_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n406_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n406_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n406_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n406(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n406_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n406_in1[ix4];
  var v1 : f32;
  { let a = v2; let b = v5; v1 = s_min(a, b); }
  var v0 : f32;
  { let x = v1; v0 = exp(x); }
  k_g0_n406_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n412_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n412_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n412_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n412(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n412_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n412_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a - b; }
  k_g0_n412_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n422_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n422_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n422_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n422(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n422_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n422_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n422_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n429_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n429_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n429_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n429_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n429_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n429_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n429(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n429_in0[gid];
  let v5 = k_g0_n429_in1[gid];
  var ix7 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v8 = k_g0_n429_in2[ix7];
  var v4 : f32;
  { let a = v5; let b = v8; v4 = select(0.0, 1.0, a < b); }
  let v10 = k_g0_n429_in3[gid];
  let v12 = k_g0_n429_in1[gid];
  var ix14 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v15 = k_g0_n429_in2[ix14];
  var v11 : f32;
  { let a = v12; let b = v15; v11 = select(0.0, 1.0, a == b); }
  var v9 : f32;
  { let a = v10; let b = v11; v9 = a * b; }
  var v3 : f32;
  { let a = v4; let b = v9; v3 = a + b; }
  let v16 = k_g0_n429_in4[gid];
  var v2 : f32;
  { let a = v3; let b = v16; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n429_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n439_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n439_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n439_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n439_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n439_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n439_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n439_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n439(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n439_in0[gid];
  let v4 = k_g0_n439_in1[gid];
  let v7 = k_g0_n439_in2[gid];
  var ix9 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v10 = k_g0_n439_in3[ix9];
  var v6 : f32;
  { let a = v7; let b = v10; v6 = select(0.0, 1.0, a < b); }
  let v12 = k_g0_n439_in4[gid];
  var ix15 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v16 = k_g0_n439_in3[ix15];
  let v17 = k_g0_n439_in2[gid];
  var v13 : f32;
  { let a = v16; let b = v17; v13 = select(0.0, 1.0, a == b); }
  var v11 : f32;
  { let a = v12; let b = v13; v11 = a * b; }
  var v5 : f32;
  { let a = v6; let b = v11; v5 = a + b; }
  var v3 : f32;
  { let a = v4; let b = v5; v3 = a - b; }
  let v18 = k_g0_n439_in5[gid];
  var v2 : f32;
  { let a = v3; let b = v18; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n439_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n442_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n442_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n442_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n442_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n442_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n442_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n442_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n442_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n442(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n442_in0[gid];
  let v5 = k_g0_n442_in1[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n442_in2[ix8];
  var ix12 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v13 = k_g0_n442_in3[ix12];
  let v14 = k_g0_n442_in4[gid];
  var v10 : f32;
  { let a = v13; let b = v14; v10 = s_max(a, b); }
  var v6 : f32;
  { let a = v9; let b = v10; v6 = a + b; }
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a * b; }
  let v15 = k_g0_n442_in5[gid];
  var v3 : f32;
  { let a = v4; let b = v15; v3 = a + b; }
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a * b; }
  var ix17 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v18 = k_g0_n442_in6[ix17];
  var v0 : f32;
  { let a = v1; let b = v18; v0 = a + b; }
  k_g0_n442_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n443_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n443_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n443_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n443_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n443(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n443_in0[gid];
  let v3 = k_g0_n443_in1[gid];
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a + b; }
  let v4 = k_g0_n443_in2[gid];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a + b; }
  k_g0_n443_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n446_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n446_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n446_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n446(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n446_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n446_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n446_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n447_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n447_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n447(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n447_out[gid] = k_g0_n447_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n449_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n449_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n449(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n449_out[gid] = k_g0_n449_in0[(o * 4u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n456_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n456_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n456_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n456(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n456_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n456_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n456_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n479_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n479_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n479_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n479_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n479_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n479_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n479_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n479_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n479(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n479_in0[gid];
  let v6 = k_g0_n479_in1[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n479_in2[ix8];
  var v5 : f32;
  { let a = v6; let b = v9; v5 = s_min(a, b); }
  var v4 : f32;
  { let x = v5; v4 = exp(x); }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v13 = k_g0_n479_in3[ix12];
  var ix16 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v17 = k_g0_n479_in4[ix16];
  let v19 = k_g0_n479_in1[gid];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v22 = k_g0_n479_in5[ix21];
  var v18 : f32;
  { let a = v19; let b = v22; v18 = a - b; }
  var v14 : f32;
  { let a = v17; let b = v18; v14 = s_max(a, b); }
  var v10 : f32;
  { let a = v13; let b = v14; v10 = a + b; }
  var v3 : f32;
  { let a = v4; let b = v10; v3 = a * b; }
  var ix24 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v25 = k_g0_n479_in6[ix24];
  var v2 : f32;
  { let a = v3; let b = v25; v2 = a - b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n479_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n483_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n483_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n483_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n483_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n483(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n483_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n483_in1[ix4];
  let v6 = k_g0_n483_in2[gid];
  var v2 : f32;
  { let a = v5; let b = v6; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n483_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n484_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n484_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n484_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n484_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n484_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n484_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n484(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v3 = k_g0_n484_in0[gid];
  let v5 = k_g0_n484_in1[gid];
  let v6 = k_g0_n484_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a - b; }
  var v2 : f32;
  { let a = v3; let b = v4; v2 = a * b; }
  let v7 = k_g0_n484_in3[gid];
  var v1 : f32;
  { let a = v2; let b = v7; v1 = a - b; }
  let v8 = k_g0_n484_in4[gid];
  var v0 : f32;
  { let a = v1; let b = v8; v0 = a + b; }
  k_g0_n484_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n486_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n486_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n486(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n486_out[gid] = k_g0_n486_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n488_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n488_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n488(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n488_out[gid] = k_g0_n488_in0[(o * 4u + 2u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n492_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n492_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n492(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n492_out[gid] = k_g0_n492_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n496_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n496_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n496_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n496_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n496_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n496_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n496_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n496(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v3 = k_g0_n496_in0[gid];
  let v5 = k_g0_n496_in1[gid];
  let v6 = k_g0_n496_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a - b; }
  var v2 : f32;
  { let a = v3; let b = v4; v2 = a * b; }
  let v8 = k_g0_n496_in3[gid];
  let v9 = k_g0_n496_in4[gid];
  var v7 : f32;
  { let a = v8; let b = v9; v7 = a * b; }
  var v1 : f32;
  { let a = v2; let b = v7; v1 = a + b; }
  let v10 = k_g0_n496_in5[gid];
  var v0 : f32;
  { let a = v1; let b = v10; v0 = a - b; }
  k_g0_n496_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n499_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n499_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n499_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n499(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n499_in0[gid];
  let v2 = k_g0_n499_in1[gid];
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n499_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n502_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n502_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n502_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n502_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n502(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n502_in0[gid];
  let v3 = k_g0_n502_in1[gid];
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a * b; }
  let v5 = k_g0_n502_in2[gid];
  let v6 = k_g0_n502_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a - b; }
  k_g0_n502_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n509_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n509_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n509_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n509_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n509_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n509_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n509_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n509_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n509(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  var ix2 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v3 = k_g0_n509_in0[ix2];
  var ix6 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v7 = k_g0_n509_in1[ix6];
  let v11 = k_g0_n509_in2[gid];
  let v12 = k_g0_n509_in3[gid];
  var v10 : f32;
  { let a = v11; let b = v12; v10 = a * b; }
  let v14 = k_g0_n509_in4[gid];
  let v15 = k_g0_n509_in5[gid];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a * b; }
  var v9 : f32;
  { let a = v10; let b = v13; v9 = a + b; }
  let v16 = k_g0_n509_in6[gid];
  var v8 : f32;
  { let a = v9; let b = v16; v8 = a / b; }
  var v4 : f32;
  { let a = v7; let b = v8; v4 = s_min(a, b); }
  var v0 : f32;
  { let a = v3; let b = v4; v0 = s_max(a, b); }
  k_g0_n509_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n516_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n516_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n516(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n516_out[gid] = k_g0_n516_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n529_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n529_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n529_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n529_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n529_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n529_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n529_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n529_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n529(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  var ix2 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v3 = k_g0_n529_in0[ix2];
  var ix6 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v7 = k_g0_n529_in1[ix6];
  let v11 = k_g0_n529_in2[gid];
  let v12 = k_g0_n529_in3[gid];
  var v10 : f32;
  { let a = v11; let b = v12; v10 = a * b; }
  let v14 = k_g0_n529_in4[gid];
  let v15 = k_g0_n529_in5[gid];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a * b; }
  var v9 : f32;
  { let a = v10; let b = v13; v9 = a + b; }
  let v16 = k_g0_n529_in6[gid];
  var v8 : f32;
  { let a = v9; let b = v16; v8 = a / b; }
  var v4 : f32;
  { let a = v7; let b = v8; v4 = s_min(a, b); }
  var v0 : f32;
  { let a = v3; let b = v4; v0 = s_max(a, b); }
  k_g0_n529_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n537_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n537_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n537_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n537_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n537_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n537_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n537_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n537(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 4096u) { return; }
  var ix1 : u32 = 0u;
  {
    var rem : u32 = gid;
    ix1 += (rem / 2048u) * 1u;
    rem = rem % 2048u;
    ix1 += (rem / 1u) * 2u;
    rem = rem % 1u;
  }
  var ix5 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix5 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  var ix8 : u32 = 0u;
  {
    var rem : u32 = ix5;
    rem = rem % 1u;
  }
  let v9 = k_g0_n537_in0[ix8];
  let v10 = k_g0_n537_in1[ix5];
  var v6 : f32;
  { let a = v9; let b = v10; v6 = a - b; }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix12 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v14 = k_g0_n537_in2[ix12];
  let v15 = k_g0_n537_in3[ix12];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a - b; }
  var v3 : f32;
  { let a = v6; let b = v13; v3 = a * b; }
  var ix18 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix18 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  let v19 = k_g0_n537_in1[ix18];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix21 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v23 = k_g0_n537_in4[ix21];
  let v24 = k_g0_n537_in5[ix21];
  var v22 : f32;
  { let a = v23; let b = v24; v22 = a - b; }
  var v16 : f32;
  { let a = v19; let b = v22; v16 = a * b; }
  var v2 : f32;
  { let a = v3; let b = v16; v2 = a + b; }
  k_g0_n537_out[gid] = v2;
}

@group(0) @binding(0) var<storage, read> k_g0_n543_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n543_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n543(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n543_out[gid] = k_g0_n543_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n549_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n549_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n549_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n549(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n549_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n549_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n549_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n551_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n551_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n551(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n551_out[gid] = k_g0_n551_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n553_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n553_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n553(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n553_out[gid] = k_g0_n553_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n555_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n555_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n555_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n555(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n555_in0[gid];
  let v2 = k_g0_n555_in1[gid];
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a - b; }
  k_g0_n555_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n559_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n559_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n559_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n559(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n559_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n559_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n559_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n564_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n564_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n564_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n564(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n564_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n564_in1[ix4];
  var v1 : f32;
  { let a = v2; let b = v5; v1 = s_min(a, b); }
  var v0 : f32;
  { let x = v1; v0 = exp(x); }
  k_g0_n564_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n570_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n570_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n570_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n570(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n570_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n570_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a - b; }
  k_g0_n570_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n580_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n580_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n580_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n580(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n580_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n580_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n580_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n587_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n587_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n587_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n587_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n587_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n587_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n587(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n587_in0[gid];
  let v5 = k_g0_n587_in1[gid];
  var ix7 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v8 = k_g0_n587_in2[ix7];
  var v4 : f32;
  { let a = v5; let b = v8; v4 = select(0.0, 1.0, a < b); }
  let v10 = k_g0_n587_in3[gid];
  let v12 = k_g0_n587_in1[gid];
  var ix14 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v15 = k_g0_n587_in2[ix14];
  var v11 : f32;
  { let a = v12; let b = v15; v11 = select(0.0, 1.0, a == b); }
  var v9 : f32;
  { let a = v10; let b = v11; v9 = a * b; }
  var v3 : f32;
  { let a = v4; let b = v9; v3 = a + b; }
  let v16 = k_g0_n587_in4[gid];
  var v2 : f32;
  { let a = v3; let b = v16; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n587_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n597_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n597_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n597_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n597_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n597_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n597_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n597_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n597(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n597_in0[gid];
  let v4 = k_g0_n597_in1[gid];
  let v7 = k_g0_n597_in2[gid];
  var ix9 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v10 = k_g0_n597_in3[ix9];
  var v6 : f32;
  { let a = v7; let b = v10; v6 = select(0.0, 1.0, a < b); }
  let v12 = k_g0_n597_in4[gid];
  var ix15 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v16 = k_g0_n597_in3[ix15];
  let v17 = k_g0_n597_in2[gid];
  var v13 : f32;
  { let a = v16; let b = v17; v13 = select(0.0, 1.0, a == b); }
  var v11 : f32;
  { let a = v12; let b = v13; v11 = a * b; }
  var v5 : f32;
  { let a = v6; let b = v11; v5 = a + b; }
  var v3 : f32;
  { let a = v4; let b = v5; v3 = a - b; }
  let v18 = k_g0_n597_in5[gid];
  var v2 : f32;
  { let a = v3; let b = v18; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n597_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n600_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n600_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n600_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n600_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n600_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n600_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n600_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n600_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n600(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n600_in0[gid];
  let v5 = k_g0_n600_in1[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n600_in2[ix8];
  var ix12 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v13 = k_g0_n600_in3[ix12];
  let v14 = k_g0_n600_in4[gid];
  var v10 : f32;
  { let a = v13; let b = v14; v10 = s_max(a, b); }
  var v6 : f32;
  { let a = v9; let b = v10; v6 = a + b; }
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a * b; }
  let v15 = k_g0_n600_in5[gid];
  var v3 : f32;
  { let a = v4; let b = v15; v3 = a + b; }
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a * b; }
  var ix17 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v18 = k_g0_n600_in6[ix17];
  var v0 : f32;
  { let a = v1; let b = v18; v0 = a + b; }
  k_g0_n600_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n601_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n601_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n601_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n601_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n601(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n601_in0[gid];
  let v3 = k_g0_n601_in1[gid];
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a + b; }
  let v4 = k_g0_n601_in2[gid];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a + b; }
  k_g0_n601_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n604_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n604_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n604_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n604(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n604_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n604_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n604_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n605_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n605_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n605(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n605_out[gid] = k_g0_n605_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n607_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n607_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n607(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n607_out[gid] = k_g0_n607_in0[(o * 4u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n614_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n614_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n614_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n614(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n614_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n614_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n614_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n637_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n637_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n637_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n637_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n637_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n637_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n637_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n637_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n637(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n637_in0[gid];
  let v6 = k_g0_n637_in1[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n637_in2[ix8];
  var v5 : f32;
  { let a = v6; let b = v9; v5 = s_min(a, b); }
  var v4 : f32;
  { let x = v5; v4 = exp(x); }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v13 = k_g0_n637_in3[ix12];
  var ix16 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v17 = k_g0_n637_in4[ix16];
  let v19 = k_g0_n637_in1[gid];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v22 = k_g0_n637_in5[ix21];
  var v18 : f32;
  { let a = v19; let b = v22; v18 = a - b; }
  var v14 : f32;
  { let a = v17; let b = v18; v14 = s_max(a, b); }
  var v10 : f32;
  { let a = v13; let b = v14; v10 = a + b; }
  var v3 : f32;
  { let a = v4; let b = v10; v3 = a * b; }
  var ix24 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v25 = k_g0_n637_in6[ix24];
  var v2 : f32;
  { let a = v3; let b = v25; v2 = a - b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n637_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n641_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n641_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n641_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n641_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n641(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n641_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n641_in1[ix4];
  let v6 = k_g0_n641_in2[gid];
  var v2 : f32;
  { let a = v5; let b = v6; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n641_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n642_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n642_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n642_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n642_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n642_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n642_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n642(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v3 = k_g0_n642_in0[gid];
  let v5 = k_g0_n642_in1[gid];
  let v6 = k_g0_n642_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a - b; }
  var v2 : f32;
  { let a = v3; let b = v4; v2 = a * b; }
  let v7 = k_g0_n642_in3[gid];
  var v1 : f32;
  { let a = v2; let b = v7; v1 = a - b; }
  let v8 = k_g0_n642_in4[gid];
  var v0 : f32;
  { let a = v1; let b = v8; v0 = a + b; }
  k_g0_n642_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n644_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n644_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n644(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n644_out[gid] = k_g0_n644_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n646_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n646_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n646(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n646_out[gid] = k_g0_n646_in0[(o * 4u + 2u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n650_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n650_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n650(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n650_out[gid] = k_g0_n650_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n654_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n654_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n654_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n654_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n654_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n654_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n654_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n654(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v3 = k_g0_n654_in0[gid];
  let v5 = k_g0_n654_in1[gid];
  let v6 = k_g0_n654_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a - b; }
  var v2 : f32;
  { let a = v3; let b = v4; v2 = a * b; }
  let v8 = k_g0_n654_in3[gid];
  let v9 = k_g0_n654_in4[gid];
  var v7 : f32;
  { let a = v8; let b = v9; v7 = a * b; }
  var v1 : f32;
  { let a = v2; let b = v7; v1 = a + b; }
  let v10 = k_g0_n654_in5[gid];
  var v0 : f32;
  { let a = v1; let b = v10; v0 = a - b; }
  k_g0_n654_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n657_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n657_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n657_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n657(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n657_in0[gid];
  let v2 = k_g0_n657_in1[gid];
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n657_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n660_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n660_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n660_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n660_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n660(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n660_in0[gid];
  let v3 = k_g0_n660_in1[gid];
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a * b; }
  let v5 = k_g0_n660_in2[gid];
  let v6 = k_g0_n660_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a - b; }
  k_g0_n660_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n667_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n667_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n667_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n667_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n667_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n667_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n667_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n667_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n667(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  var ix2 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v3 = k_g0_n667_in0[ix2];
  var ix6 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v7 = k_g0_n667_in1[ix6];
  let v11 = k_g0_n667_in2[gid];
  let v12 = k_g0_n667_in3[gid];
  var v10 : f32;
  { let a = v11; let b = v12; v10 = a * b; }
  let v14 = k_g0_n667_in4[gid];
  let v15 = k_g0_n667_in5[gid];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a * b; }
  var v9 : f32;
  { let a = v10; let b = v13; v9 = a + b; }
  let v16 = k_g0_n667_in6[gid];
  var v8 : f32;
  { let a = v9; let b = v16; v8 = a / b; }
  var v4 : f32;
  { let a = v7; let b = v8; v4 = s_min(a, b); }
  var v0 : f32;
  { let a = v3; let b = v4; v0 = s_max(a, b); }
  k_g0_n667_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n674_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n674_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n674(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n674_out[gid] = k_g0_n674_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n687_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n687_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n687_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n687_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n687_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n687_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n687_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n687_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n687(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  var ix2 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v3 = k_g0_n687_in0[ix2];
  var ix6 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v7 = k_g0_n687_in1[ix6];
  let v11 = k_g0_n687_in2[gid];
  let v12 = k_g0_n687_in3[gid];
  var v10 : f32;
  { let a = v11; let b = v12; v10 = a * b; }
  let v14 = k_g0_n687_in4[gid];
  let v15 = k_g0_n687_in5[gid];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a * b; }
  var v9 : f32;
  { let a = v10; let b = v13; v9 = a + b; }
  let v16 = k_g0_n687_in6[gid];
  var v8 : f32;
  { let a = v9; let b = v16; v8 = a / b; }
  var v4 : f32;
  { let a = v7; let b = v8; v4 = s_min(a, b); }
  var v0 : f32;
  { let a = v3; let b = v4; v0 = s_max(a, b); }
  k_g0_n687_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n695_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n695_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n695_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n695_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n695_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n695_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n695_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n695(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 4096u) { return; }
  var ix1 : u32 = 0u;
  {
    var rem : u32 = gid;
    ix1 += (rem / 2048u) * 1u;
    rem = rem % 2048u;
    ix1 += (rem / 1u) * 2u;
    rem = rem % 1u;
  }
  var ix5 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix5 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  var ix8 : u32 = 0u;
  {
    var rem : u32 = ix5;
    rem = rem % 1u;
  }
  let v9 = k_g0_n695_in0[ix8];
  let v10 = k_g0_n695_in1[ix5];
  var v6 : f32;
  { let a = v9; let b = v10; v6 = a - b; }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix12 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v14 = k_g0_n695_in2[ix12];
  let v15 = k_g0_n695_in3[ix12];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a - b; }
  var v3 : f32;
  { let a = v6; let b = v13; v3 = a * b; }
  var ix18 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix18 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  let v19 = k_g0_n695_in1[ix18];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix21 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v23 = k_g0_n695_in4[ix21];
  let v24 = k_g0_n695_in5[ix21];
  var v22 : f32;
  { let a = v23; let b = v24; v22 = a - b; }
  var v16 : f32;
  { let a = v19; let b = v22; v16 = a * b; }
  var v2 : f32;
  { let a = v3; let b = v16; v2 = a + b; }
  k_g0_n695_out[gid] = v2;
}

@group(0) @binding(0) var<storage, read> k_g0_n701_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n701_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n701(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n701_out[gid] = k_g0_n701_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n707_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n707_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n707_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n707(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n707_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n707_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n707_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n709_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n709_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n709(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n709_out[gid] = k_g0_n709_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n711_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n711_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n711(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n711_out[gid] = k_g0_n711_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n713_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n713_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n713_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n713(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n713_in0[gid];
  let v2 = k_g0_n713_in1[gid];
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a - b; }
  k_g0_n713_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n717_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n717_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n717_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n717(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n717_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n717_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n717_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n722_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n722_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n722_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n722(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n722_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n722_in1[ix4];
  var v1 : f32;
  { let a = v2; let b = v5; v1 = s_min(a, b); }
  var v0 : f32;
  { let x = v1; v0 = exp(x); }
  k_g0_n722_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n728_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n728_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n728_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n728(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n728_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n728_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a - b; }
  k_g0_n728_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n738_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n738_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n738_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n738(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n738_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n738_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n738_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n745_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n745_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n745_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n745_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n745_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n745_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n745(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n745_in0[gid];
  let v5 = k_g0_n745_in1[gid];
  var ix7 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v8 = k_g0_n745_in2[ix7];
  var v4 : f32;
  { let a = v5; let b = v8; v4 = select(0.0, 1.0, a < b); }
  let v10 = k_g0_n745_in3[gid];
  let v12 = k_g0_n745_in1[gid];
  var ix14 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v15 = k_g0_n745_in2[ix14];
  var v11 : f32;
  { let a = v12; let b = v15; v11 = select(0.0, 1.0, a == b); }
  var v9 : f32;
  { let a = v10; let b = v11; v9 = a * b; }
  var v3 : f32;
  { let a = v4; let b = v9; v3 = a + b; }
  let v16 = k_g0_n745_in4[gid];
  var v2 : f32;
  { let a = v3; let b = v16; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n745_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n755_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n755_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n755_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n755_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n755_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n755_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n755_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n755(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n755_in0[gid];
  let v4 = k_g0_n755_in1[gid];
  let v7 = k_g0_n755_in2[gid];
  var ix9 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v10 = k_g0_n755_in3[ix9];
  var v6 : f32;
  { let a = v7; let b = v10; v6 = select(0.0, 1.0, a < b); }
  let v12 = k_g0_n755_in4[gid];
  var ix15 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v16 = k_g0_n755_in3[ix15];
  let v17 = k_g0_n755_in2[gid];
  var v13 : f32;
  { let a = v16; let b = v17; v13 = select(0.0, 1.0, a == b); }
  var v11 : f32;
  { let a = v12; let b = v13; v11 = a * b; }
  var v5 : f32;
  { let a = v6; let b = v11; v5 = a + b; }
  var v3 : f32;
  { let a = v4; let b = v5; v3 = a - b; }
  let v18 = k_g0_n755_in5[gid];
  var v2 : f32;
  { let a = v3; let b = v18; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n755_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n758_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n758_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n758_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n758_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n758_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n758_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n758_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n758_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n758(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n758_in0[gid];
  let v5 = k_g0_n758_in1[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n758_in2[ix8];
  var ix12 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v13 = k_g0_n758_in3[ix12];
  let v14 = k_g0_n758_in4[gid];
  var v10 : f32;
  { let a = v13; let b = v14; v10 = s_max(a, b); }
  var v6 : f32;
  { let a = v9; let b = v10; v6 = a + b; }
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a * b; }
  let v15 = k_g0_n758_in5[gid];
  var v3 : f32;
  { let a = v4; let b = v15; v3 = a + b; }
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a * b; }
  var ix17 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v18 = k_g0_n758_in6[ix17];
  var v0 : f32;
  { let a = v1; let b = v18; v0 = a + b; }
  k_g0_n758_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n759_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n759_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n759_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n759_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n759(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n759_in0[gid];
  let v3 = k_g0_n759_in1[gid];
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a + b; }
  let v4 = k_g0_n759_in2[gid];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a + b; }
  k_g0_n759_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n762_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n762_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n762_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n762(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n762_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n762_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n762_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n763_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n763_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n763(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n763_out[gid] = k_g0_n763_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n765_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n765_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n765(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n765_out[gid] = k_g0_n765_in0[(o * 4u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n772_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n772_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n772_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n772(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n772_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n772_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n772_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n795_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n795_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n795_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n795_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n795_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n795_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n795_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n795_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n795(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n795_in0[gid];
  let v6 = k_g0_n795_in1[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n795_in2[ix8];
  var v5 : f32;
  { let a = v6; let b = v9; v5 = s_min(a, b); }
  var v4 : f32;
  { let x = v5; v4 = exp(x); }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v13 = k_g0_n795_in3[ix12];
  var ix16 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v17 = k_g0_n795_in4[ix16];
  let v19 = k_g0_n795_in1[gid];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v22 = k_g0_n795_in5[ix21];
  var v18 : f32;
  { let a = v19; let b = v22; v18 = a - b; }
  var v14 : f32;
  { let a = v17; let b = v18; v14 = s_max(a, b); }
  var v10 : f32;
  { let a = v13; let b = v14; v10 = a + b; }
  var v3 : f32;
  { let a = v4; let b = v10; v3 = a * b; }
  var ix24 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v25 = k_g0_n795_in6[ix24];
  var v2 : f32;
  { let a = v3; let b = v25; v2 = a - b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n795_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n799_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n799_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n799_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n799_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n799(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n799_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n799_in1[ix4];
  let v6 = k_g0_n799_in2[gid];
  var v2 : f32;
  { let a = v5; let b = v6; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n799_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n800_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n800_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n800_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n800_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n800_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n800_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n800(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v3 = k_g0_n800_in0[gid];
  let v5 = k_g0_n800_in1[gid];
  let v6 = k_g0_n800_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a - b; }
  var v2 : f32;
  { let a = v3; let b = v4; v2 = a * b; }
  let v7 = k_g0_n800_in3[gid];
  var v1 : f32;
  { let a = v2; let b = v7; v1 = a - b; }
  let v8 = k_g0_n800_in4[gid];
  var v0 : f32;
  { let a = v1; let b = v8; v0 = a + b; }
  k_g0_n800_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n802_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n802_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n802(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n802_out[gid] = k_g0_n802_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n804_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n804_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n804(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n804_out[gid] = k_g0_n804_in0[(o * 4u + 2u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n808_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n808_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n808(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n808_out[gid] = k_g0_n808_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n812_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n812_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n812_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n812_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n812_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n812_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n812_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n812(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v3 = k_g0_n812_in0[gid];
  let v5 = k_g0_n812_in1[gid];
  let v6 = k_g0_n812_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a - b; }
  var v2 : f32;
  { let a = v3; let b = v4; v2 = a * b; }
  let v8 = k_g0_n812_in3[gid];
  let v9 = k_g0_n812_in4[gid];
  var v7 : f32;
  { let a = v8; let b = v9; v7 = a * b; }
  var v1 : f32;
  { let a = v2; let b = v7; v1 = a + b; }
  let v10 = k_g0_n812_in5[gid];
  var v0 : f32;
  { let a = v1; let b = v10; v0 = a - b; }
  k_g0_n812_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n815_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n815_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n815_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n815(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n815_in0[gid];
  let v2 = k_g0_n815_in1[gid];
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n815_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n818_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n818_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n818_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n818_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n818(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v2 = k_g0_n818_in0[gid];
  let v3 = k_g0_n818_in1[gid];
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a * b; }
  let v5 = k_g0_n818_in2[gid];
  let v6 = k_g0_n818_in2[gid];
  var v4 : f32;
  { let a = v5; let b = v6; v4 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a - b; }
  k_g0_n818_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n825_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n825_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n825_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n825_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n825_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n825_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n825_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n825_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n825(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  var ix2 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v3 = k_g0_n825_in0[ix2];
  var ix6 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v7 = k_g0_n825_in1[ix6];
  let v11 = k_g0_n825_in2[gid];
  let v12 = k_g0_n825_in3[gid];
  var v10 : f32;
  { let a = v11; let b = v12; v10 = a * b; }
  let v14 = k_g0_n825_in4[gid];
  let v15 = k_g0_n825_in5[gid];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a * b; }
  var v9 : f32;
  { let a = v10; let b = v13; v9 = a + b; }
  let v16 = k_g0_n825_in6[gid];
  var v8 : f32;
  { let a = v9; let b = v16; v8 = a / b; }
  var v4 : f32;
  { let a = v7; let b = v8; v4 = s_min(a, b); }
  var v0 : f32;
  { let a = v3; let b = v4; v0 = s_max(a, b); }
  k_g0_n825_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n832_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n832_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n832(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n832_out[gid] = k_g0_n832_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n845_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n845_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n845_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n845_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n845_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n845_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n845_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n845_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n845(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  var ix2 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v3 = k_g0_n845_in0[ix2];
  var ix6 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v7 = k_g0_n845_in1[ix6];
  let v11 = k_g0_n845_in2[gid];
  let v12 = k_g0_n845_in3[gid];
  var v10 : f32;
  { let a = v11; let b = v12; v10 = a * b; }
  let v14 = k_g0_n845_in4[gid];
  let v15 = k_g0_n845_in5[gid];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a * b; }
  var v9 : f32;
  { let a = v10; let b = v13; v9 = a + b; }
  let v16 = k_g0_n845_in6[gid];
  var v8 : f32;
  { let a = v9; let b = v16; v8 = a / b; }
  var v4 : f32;
  { let a = v7; let b = v8; v4 = s_min(a, b); }
  var v0 : f32;
  { let a = v3; let b = v4; v0 = s_max(a, b); }
  k_g0_n845_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n853_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n853_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n853_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n853_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n853_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n853_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n853_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n853(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 4096u) { return; }
  var ix1 : u32 = 0u;
  {
    var rem : u32 = gid;
    ix1 += (rem / 2048u) * 1u;
    rem = rem % 2048u;
    ix1 += (rem / 1u) * 2u;
    rem = rem % 1u;
  }
  var ix5 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix5 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  var ix8 : u32 = 0u;
  {
    var rem : u32 = ix5;
    rem = rem % 1u;
  }
  let v9 = k_g0_n853_in0[ix8];
  let v10 = k_g0_n853_in1[ix5];
  var v6 : f32;
  { let a = v9; let b = v10; v6 = a - b; }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix12 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v14 = k_g0_n853_in2[ix12];
  let v15 = k_g0_n853_in3[ix12];
  var v13 : f32;
  { let a = v14; let b = v15; v13 = a - b; }
  var v3 : f32;
  { let a = v6; let b = v13; v3 = a * b; }
  var ix18 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 2u;
    ix18 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  let v19 = k_g0_n853_in1[ix18];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix21 += (rem / 2u) * 1u;
    rem = rem % 2u;
    rem = rem % 1u;
  }
  let v23 = k_g0_n853_in4[ix21];
  let v24 = k_g0_n853_in5[ix21];
  var v22 : f32;
  { let a = v23; let b = v24; v22 = a - b; }
  var v16 : f32;
  { let a = v19; let b = v22; v16 = a * b; }
  var v2 : f32;
  { let a = v3; let b = v16; v2 = a + b; }
  k_g0_n853_out[gid] = v2;
}

@group(0) @binding(0) var<storage, read> k_g0_n859_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n859_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n859(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n859_out[gid] = k_g0_n859_in0[(o * 2u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n880_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n880_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n880_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n880_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n880_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n880_in5 : array<f32>;
@group(0) @binding(6) var<storage, read_write> k_g0_n880_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n880(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 8192u) { return; }
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 4u;
    ix3 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  let v5 = k_g0_n880_in0[ix3];
  var ix7 : u32 = 0u;
  {
    var rem : u32 = ix3;
    rem = rem % 1u;
  }
  let v8 = k_g0_n880_in1[ix7];
  var v4 : f32;
  { let a = v5; let b = v8; v4 = select(0.0, 1.0, a < b); }
  var ix10 : u32 = 0u;
  {
    var rem : u32 = gid;
    ix10 += (rem / 4u) * 1u;
    rem = rem % 4u;
    rem = rem % 1u;
  }
  let v11 = k_g0_n880_in2[ix10];
  var v1 : f32;
  { let a = v4; let b = v11; v1 = a * b; }
  var ix14 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 4u;
    ix14 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  var ix18 : u32 = 0u;
  {
    var rem : u32 = ix14;
    rem = rem % 1u;
  }
  let v19 = k_g0_n880_in3[ix18];
  let v20 = k_g0_n880_in0[ix14];
  var v16 : f32;
  { let a = v19; let b = v20; v16 = select(0.0, 1.0, a < b); }
  let v22 = k_g0_n880_in0[ix14];
  var ix24 : u32 = 0u;
  {
    var rem : u32 = ix14;
    rem = rem % 1u;
  }
  let v25 = k_g0_n880_in4[ix24];
  var v21 : f32;
  { let a = v22; let b = v25; v21 = select(0.0, 1.0, a < b); }
  var v15 : f32;
  { let a = v16; let b = v21; v15 = a * b; }
  var ix27 : u32 = 0u;
  {
    var rem : u32 = gid;
    ix27 += (rem / 4u) * 1u;
    rem = rem % 4u;
    rem = rem % 1u;
  }
  let v28 = k_g0_n880_in5[ix27];
  var v12 : f32;
  { let a = v15; let b = v28; v12 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v12; v0 = a + b; }
  k_g0_n880_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n890_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n890_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n890(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n890_out[gid] = k_g0_n890_in0[(o * 2u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n897_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n897_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n897_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n897_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n897_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n897_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n897(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 8192u) { return; }
  let v1 = k_g0_n897_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 4u;
    ix4 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  var ix8 : u32 = 0u;
  {
    var rem : u32 = ix4;
    rem = rem % 1u;
  }
  let v9 = k_g0_n897_in1[ix8];
  let v10 = k_g0_n897_in2[ix4];
  var v6 : f32;
  { let a = v9; let b = v10; v6 = select(0.0, 1.0, a < b); }
  let v12 = k_g0_n897_in2[ix4];
  var ix14 : u32 = 0u;
  {
    var rem : u32 = ix4;
    rem = rem % 1u;
  }
  let v15 = k_g0_n897_in3[ix14];
  var v11 : f32;
  { let a = v12; let b = v15; v11 = select(0.0, 1.0, a < b); }
  var v5 : f32;
  { let a = v6; let b = v11; v5 = a * b; }
  var ix17 : u32 = 0u;
  {
    var rem : u32 = gid;
    ix17 += (rem / 4u) * 1u;
    rem = rem % 4u;
    rem = rem % 1u;
  }
  let v18 = k_g0_n897_in4[ix17];
  var v2 : f32;
  { let a = v5; let b = v18; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n897_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n902_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n902_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n902(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n902_out[gid] = k_g0_n902_in0[(o * 4u + 3u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n913_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n913_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n913_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n913_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n913_in4 : array<f32>;
@group(0) @binding(5) var<storage, read_write> k_g0_n913_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n913(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 8192u) { return; }
  var ix1 : u32 = 0u;
  {
    var rem : u32 = gid;
    ix1 += (rem / 2048u) * 1u;
    rem = rem % 2048u;
    ix1 += (rem / 1u) * 4u;
    rem = rem % 1u;
  }
  let v3 = k_g0_n913_in0[ix1];
  var ix6 : u32 = 0u;
  {
    var rem : u32 = ix1;
    rem = rem % 4u;
    ix6 += (rem / 1u) * 1u;
    rem = rem % 1u;
  }
  var ix9 : u32 = 0u;
  {
    var rem : u32 = ix6;
    rem = rem % 1u;
  }
  let v10 = k_g0_n913_in1[ix9];
  let v11 = k_g0_n913_in2[ix6];
  var v7 : f32;
  { let a = v10; let b = v11; v7 = select(0.0, 1.0, a < b); }
  var ix13 : u32 = 0u;
  {
    var rem : u32 = ix1;
    ix13 += (rem / 4u) * 1u;
    rem = rem % 4u;
    rem = rem % 1u;
  }
  let v15 = k_g0_n913_in3[ix13];
  var ix17 : u32 = 0u;
  {
    var rem : u32 = ix13;
    rem = rem % 1u;
  }
  let v18 = k_g0_n913_in4[ix17];
  var v14 : f32;
  { let a = v15; let b = v18; v14 = a + b; }
  var v4 : f32;
  { let a = v7; let b = v14; v4 = a * b; }
  var v2 : f32;
  { let a = v3; let b = v4; v2 = a + b; }
  k_g0_n913_out[gid] = v2;
}

@group(0) @binding(0) var<storage, read> k_g0_n917_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n917_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n917(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n917_out[gid] = k_g0_n917_in0[(o * 4u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n919_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n919_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n919(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n919_out[gid] = k_g0_n919_in0[(o * 4u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n923_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n923_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n923(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n923_out[gid] = k_g0_n923_in0[(o * 4u + 1u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n926_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n926_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n926(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n926_out[gid] = k_g0_n926_in0[(o * 4u + 0u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n928_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n928_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n928(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n928_out[gid] = k_g0_n928_in0[(o * 4u + 2u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n930_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n930_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n930_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n930(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n930_in0[gid];
  let v2 = k_g0_n930_in1[gid];
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a - b; }
  k_g0_n930_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n933_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n933_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n933_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n933(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n933_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n933_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = a / b; }
  k_g0_n933_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n956_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n956_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n956_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n956_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n956_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n956_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n956_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n956_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n956(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n956_in0[gid];
  let v6 = k_g0_n956_in1[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n956_in2[ix8];
  var v5 : f32;
  { let a = v6; let b = v9; v5 = s_min(a, b); }
  var v4 : f32;
  { let x = v5; v4 = exp(x); }
  var ix12 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v13 = k_g0_n956_in3[ix12];
  var ix16 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v17 = k_g0_n956_in4[ix16];
  let v19 = k_g0_n956_in1[gid];
  var ix21 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v22 = k_g0_n956_in5[ix21];
  var v18 : f32;
  { let a = v19; let b = v22; v18 = a - b; }
  var v14 : f32;
  { let a = v17; let b = v18; v14 = s_max(a, b); }
  var v10 : f32;
  { let a = v13; let b = v14; v10 = a + b; }
  var v3 : f32;
  { let a = v4; let b = v10; v3 = a * b; }
  var ix24 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v25 = k_g0_n956_in6[ix24];
  var v2 : f32;
  { let a = v3; let b = v25; v2 = a - b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a * b; }
  k_g0_n956_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n960_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n960_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n960_in2 : array<f32>;
@group(0) @binding(3) var<storage, read_write> k_g0_n960_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n960(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n960_in0[gid];
  var ix4 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v5 = k_g0_n960_in1[ix4];
  let v6 = k_g0_n960_in2[gid];
  var v2 : f32;
  { let a = v5; let b = v6; v2 = a * b; }
  var v0 : f32;
  { let a = v1; let b = v2; v0 = a + b; }
  k_g0_n960_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n966_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n966_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n966(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n966_out[gid] = k_g0_n966_in0[(o * 4u + 2u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n968_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n968_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n968(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n968_out[gid] = k_g0_n968_in0[(o * 4u + 2u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n972_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n972_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n972(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let i = gid % 2048u;
  let t = gid / 2048u;
  let s = t % 1u;
  let o = t / 1u;
  k_g0_n972_out[gid] = k_g0_n972_in0[(o * 4u + 2u + s) * 2048u + i];
}

@group(0) @binding(0) var<storage, read> k_g0_n977_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n977_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n977_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n977_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n977_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n977_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n977_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n977_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n977(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v5 = k_g0_n977_in0[gid];
  var ix7 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v8 = k_g0_n977_in1[ix7];
  var v4 : f32;
  { let a = v5; let b = v8; v4 = a / b; }
  let v10 = k_g0_n977_in2[gid];
  let v11 = k_g0_n977_in3[gid];
  var v9 : f32;
  { let a = v10; let b = v11; v9 = a - b; }
  var v3 : f32;
  { let a = v4; let b = v9; v3 = a * b; }
  let v13 = k_g0_n977_in4[gid];
  let v14 = k_g0_n977_in5[gid];
  var v12 : f32;
  { let a = v13; let b = v14; v12 = a * b; }
  var v2 : f32;
  { let a = v3; let b = v12; v2 = a + b; }
  let v15 = k_g0_n977_in6[gid];
  var v1 : f32;
  { let a = v2; let b = v15; v1 = a - b; }
  var v0 : f32;
  { let x = v1; v0 = abs(x); }
  k_g0_n977_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n978_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n978_in1 : array<f32>;
@group(0) @binding(2) var<storage, read> k_g0_n978_in2 : array<f32>;
@group(0) @binding(3) var<storage, read> k_g0_n978_in3 : array<f32>;
@group(0) @binding(4) var<storage, read> k_g0_n978_in4 : array<f32>;
@group(0) @binding(5) var<storage, read> k_g0_n978_in5 : array<f32>;
@group(0) @binding(6) var<storage, read> k_g0_n978_in6 : array<f32>;
@group(0) @binding(7) var<storage, read_write> k_g0_n978_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n978(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v6 = k_g0_n978_in0[gid];
  var ix8 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v9 = k_g0_n978_in1[ix8];
  var v5 : f32;
  { let a = v6; let b = v9; v5 = a / b; }
  let v11 = k_g0_n978_in2[gid];
  let v12 = k_g0_n978_in3[gid];
  var v10 : f32;
  { let a = v11; let b = v12; v10 = a - b; }
  var v4 : f32;
  { let a = v5; let b = v10; v4 = a * b; }
  let v13 = k_g0_n978_in4[gid];
  var v3 : f32;
  { let a = v4; let b = v13; v3 = a - b; }
  let v14 = k_g0_n978_in5[gid];
  var v2 : f32;
  { let a = v3; let b = v14; v2 = a + b; }
  var v1 : f32;
  { let x = v2; v1 = abs(x); }
  let v15 = k_g0_n978_in6[gid];
  var v0 : f32;
  { let a = v1; let b = v15; v0 = a + b; }
  k_g0_n978_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n982_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n982_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n982_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n982(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 2048u) { return; }
  let v1 = k_g0_n982_in0[gid];
  var ix3 : u32 = 0u;
  {
    var rem : u32 = gid;
    rem = rem % 1u;
  }
  let v4 = k_g0_n982_in1[ix3];
  var v0 : f32;
  { let a = v1; let b = v4; v0 = s_pow(a, b); }
  k_g0_n982_out[gid] = v0;
}

@group(0) @binding(0) var<storage, read> k_g0_n983_in0 : array<f32>;
@group(0) @binding(1) var<storage, read_write> k_g0_n983_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n983(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 1u) { return; }
  let i = gid % 1u;
  let o = gid / 1u;
  var acc : f32 = 0.0;
  for (var d : u32 = 0u; d < 2048u; d++) { acc = acc + k_g0_n983_in0[(o * 2048u + d) * 1u + i]; }
  k_g0_n983_out[gid] = acc;
}

@group(0) @binding(0) var<storage, read> k_g0_n986_in0 : array<f32>;
@group(0) @binding(1) var<storage, read> k_g0_n986_in1 : array<f32>;
@group(0) @binding(2) var<storage, read_write> k_g0_n986_out : array<f32>;
@compute @workgroup_size(64)
fn k_g0_n986(@builtin(global_invocation_id) id : vec3<u32>) {
  let gid = id.x;
  if (gid >= 1u) { return; }
  let v2 = k_g0_n986_in0[gid];
  let v3 = k_g0_n986_in1[gid];
  var v1 : f32;
  { let a = v2; let b = v3; v1 = a / b; }
  var v0 : f32;
  { let x = v1; v0 = sqrt(x); }
  k_g0_n986_out[gid] = v0;
}

