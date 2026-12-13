// Shared BatchNorm activations and derivatives. Spec: ACT (0 identity, 1 SiLU, 2 ReLU).
fn bn_act(z: vec4<f32>) -> vec4<f32> {
    switch ACT {
        case 1u: { return z / (vec4<f32>(1.0) + exp(-z)); }
        case 2u: { return max(z, vec4<f32>(0.0)); }
        default: { return z; }
    }
}

fn bn_act_f32(z: f32) -> f32 {
    switch ACT {
        case 1u: { return z / (1.0 + exp(-z)); }
        case 2u: { return max(z, 0.0); }
        default: { return z; }
    }
}

fn bn_act_grad(z: vec4<f32>) -> vec4<f32> {
    switch ACT {
        case 1u: { let s = vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-z)); return s * (vec4<f32>(1.0) + z * (vec4<f32>(1.0) - s)); }
        case 2u: { return select(vec4<f32>(0.0), vec4<f32>(1.0), z > vec4<f32>(0.0)); }
        default: { return vec4<f32>(1.0); }
    }
}

fn bn_act_grad_f32(z: f32) -> f32 {
    switch ACT {
        case 1u: { let s = 1.0 / (1.0 + exp(-z)); return s * (1.0 + z * (1.0 - s)); }
        case 2u: { return select(0.0, 1.0, z > 0.0); }
        default: { return 1.0; }
    }
}
