// Exact integer IEEE-754 RNE f32-bits -> binary16-bits helpers for `cast_many_f32_to_f16`.
// Bit-exact with `half::f16::from_f32` and `kernels::strided::{cast, cast_f16_vec4}` (signed zero,
// subnormals, round-to-nearest-even, overflow to +/-Inf, and `half`-crate NaN payloads).
// Uses pure u32 bit arithmetic so no `shader-f16` extension is required.

fn f16bits_u32(b: u32) -> u32 {
  let sgn = (b >> 16u) & 0x8000u;
  let a = b & 0x7fffffffu;
  if (a > 0x7f800000u) { return sgn | 0x7e00u | ((a >> 13u) & 0x3ffu); }
  if (a >= 0x477ff000u) { return sgn | 0x7c00u; }
  let e = i32(a >> 23u) - 127;
  if (e >= -14) {
    var out = (u32(e + 15) << 10u) | ((a >> 13u) & 0x3ffu);
    let rem = a & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u) == 1u)) { out += 1u; }
    return sgn | out;
  }
  if (e < -25) { return sgn; }
  let m = (a & 0x7fffffu) | 0x800000u;
  let s = u32(-e - 1);
  var out = m >> s;
  let rem = m & ((1u << s) - 1u);
  let half = 1u << (s - 1u);
  if (rem > half || (rem == half && (out & 1u) == 1u)) { out += 1u; }
  return sgn | out;
}

fn cast_f32x4_to_f16x4(bx: vec4<u32>) -> vec2<u32> {
  let ax = bx & vec4<u32>(0x7fffffffu);
  let is_zero = ax == vec4<u32>(0u);
  let is_norm = (ax >= vec4<u32>(0x38800000u)) & (ax < vec4<u32>(0x477ff000u));
  if (all(is_norm | is_zero)) {
    let sgn = (bx >> vec4<u32>(16u)) & vec4<u32>(0x8000u);
    let norm = ((ax - vec4<u32>(0x38000000u)) + vec4<u32>(0x0fffu) + ((ax >> vec4<u32>(13u)) & vec4<u32>(1u))) >> vec4<u32>(13u);
    let h = sgn | select(norm, vec4<u32>(0u), is_zero);
    return vec2<u32>(h.x | (h.y << 16u), h.z | (h.w << 16u));
  }
  return vec2<u32>(
    f16bits_u32(bx.x) | (f16bits_u32(bx.y) << 16u),
    f16bits_u32(bx.z) | (f16bits_u32(bx.w) << 16u),
  );
}
