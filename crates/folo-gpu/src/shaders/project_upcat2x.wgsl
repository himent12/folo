// Each lane projects two horizontally adjacent coarse cells into four output
// channels. After the prefix it owns two rows of four pixels per channel.
// Params: 0 = lo, 1 = area (h*w), 2 = pitch (w/2), 3 = hi + detail, 4 = hi, 5 = out.
const BM: u32 = 64u;
const BK: u32 = 16u;
const TX: u32 = 8u;
const TY: u32 = 16u;
var<workgroup> tile: array<vec4<f32>, BK * TX * 2u>;
var<workgroup> wt: array<f32, BK * (BM + 1u)>;

fn fetch_weights(i: u32, base: u32, width: u32, k: u32) {
  let j = i / (BK / 4u);
  let q = i % (BK / 4u) * 4u;
  let t = vec4<f32>(coeff[((base + j) * width + k + q) / 4u]);
  wt[(q + 0u) * (BM + 1u) + j] = t.x;
  wt[(q + 1u) * (BM + 1u) + j] = t.y;
  wt[(q + 2u) * (BM + 1u) + j] = t.z;
  wt[(q + 3u) * (BM + 1u) + j] = t.w;
}

fn read_skip(i: u32, n: u32, k: u32, offset: u32, pitch: u32, b: u32, live: bool) {
  var v = vec4<f32>(0.0);
  if (live) {
    let c = i / (TX * 2u);
    let r = (i / TX) % 2u;
    let boundary = pu(4u);
    let at = offset + r * pitch;
    if (k + c < boundary) {
      v = vec4<f32>(skip[(b * boundary + k + c) * n + at]);
    } else {
      let detail_ch = pu(3u) - boundary;
      v = vec4<f32>(detail[(b * detail_ch + (k + c - boundary)) * n + at]);
    }
  }
  tile[i] = v;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let tx = lane % TX;
  let ty = lane / TX;
  let col = id.x * TX + tx;
  let row = id.y * BM;
  let b = id.z;
  let lo = pu(0u);
  let hi = pu(3u);
  let area = pu(1u);
  let pitch = pu(2u); // coarse width in vec2, also fine width in vec4
  let out_ch = pu(5u);
  let coarse_plane = area / 2u;
  let live = col < coarse_plane;
  let fine_pos = col + (col / pitch) * pitch;
  var v0 = vec2<f32>(0.0);
  var v1 = vec2<f32>(0.0);
  var v2 = vec2<f32>(0.0);
  var v3 = vec2<f32>(0.0);
  for (var k = 0u; k < lo; k += BK) {
    fetch_weights(lane, row, lo + hi, k);
    fetch_weights(lane + 128u, row, lo + hi, k);
    var x = vec2<f32>(0.0);
    if (live) { x = vec2<f32>(coarse[(b * lo + k + ty) * coarse_plane + col]); }
    tile[lane] = vec4<f32>(x, 0.0, 0.0);
    workgroupBarrier();
    // PREFIX
    workgroupBarrier();
  }
  var a0 = v0.xxyy; var b0 = v0.xxyy;
  var a1 = v1.xxyy; var b1 = v1.xxyy;
  var a2 = v2.xxyy; var b2 = v2.xxyy;
  var a3 = v3.xxyy; var b3 = v3.xxyy;
  for (var k = 0u; k < hi; k += BK) {
    fetch_weights(lane, row, lo + hi, lo + k);
    fetch_weights(lane + 128u, row, lo + hi, lo + k);
    read_skip(lane, area, k, fine_pos, pitch, b, live);
    read_skip(lane + 128u, area, k, fine_pos, pitch, b, live);
    workgroupBarrier();
    // SUFFIX
    workgroupBarrier();
  }
  if (live) {
    // STORES
  }
}
