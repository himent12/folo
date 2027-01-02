//! ONNX graph builder: value names, nodes, initializers, layer helpers, and `ModelProto` encoding.

use std::collections::{BTreeMap, HashSet};
use std::ops::Range;

use folo_core::{CpuStorage, DType, Device, Storage, Tensor, f16};
use folo_nn::{Activation, Conv2d, ConvBnAct, Linear};

use super::proto::{self, AttrValue, DataType, Msg};
use super::{INPUT, IR_VERSION, OPSET, OnnxValue};
use crate::{Error, Result};

/// A convolution whose initializer names can be reused across levels and refinement steps.
pub(super) struct ConvInit {
    cfg: folo_nn::Conv2dConfig,
    weight: String,
    bias: Option<String>,
}

pub(super) fn ints(v: &[i64]) -> AttrValue {
    AttrValue::Ints(v.to_vec())
}

/// An encoded `TensorProto`. `finish` appends the raw data of a weight, its last field, straight to the file.
struct Init {
    proto: Msg,
    weight: Option<Weight>,
}

/// A weight that `finish` still has to write, with the type and size that its header already states.
struct Weight {
    name: String,
    data: Tensor,
    dtype: DType,
    bytes: usize,
}

impl Weight {
    fn append_to(&self, out: &mut Vec<u8>) -> Result<()> {
        // Row-major CPU data is copied from where it lies, under its read lock.
        let copied = self.data.with_view(|v| match (v.storage, v.layout.contiguous_range()) {
            (Storage::Cpu(host), Some(elements)) => self.append(out, host, elements).map(|()| true),
            _ => Ok(false),
        })?;
        if !copied {
            let host = self.data.to_cpu_storage()?;
            self.append(out, &host, 0..host.len())?;
        }
        Ok(())
    }

    fn append(&self, out: &mut Vec<u8>, host: &CpuStorage, elements: Range<usize>) -> Result<()> {
        let size = host.dtype().size_in_bytes();
        let raw = host.as_bytes().get(elements.start * size..elements.end * size);
        // The data can be the model's own, so another handle may have converted it since the header was written.
        let Some(raw) = raw.filter(|raw| host.dtype() == self.dtype && raw.len() == self.bytes) else {
            return Err(Error::Unsupported(format!(
                "ONNX export: tensor `{}` changed during the export (expected {} bytes of {}, found {})",
                self.name,
                self.bytes,
                self.dtype,
                host.dtype()
            )));
        };
        let start = out.len();
        out.extend_from_slice(raw);
        if cfg!(target_endian = "big") {
            out[start..].chunks_exact_mut(size).for_each(<[u8]>::reverse);
        }
        Ok(())
    }
}

pub(super) struct Graph {
    pub(super) elem: DataType,
    nodes: Msg,
    ops: Vec<String>,
    inits: Vec<Init>,
    names: HashSet<String>,
    pub(super) used: HashSet<String>,
    consts: BTreeMap<Vec<i64>, String>,
    /// The stride-4 backbone features of the v2 body, once it is in the graph.
    pub(super) p2: Option<String>,
}

macro_rules! graph_bin_ops {
    ($($fn:ident => $op:literal),* $(,)?) => {
        $(pub(super) fn $fn(&mut self, name: &str, a: &str, b: &str) -> String { self.op($op, name, &[a, b]) })*
    };
}
macro_rules! graph_axis_ops {
    ($($fn:ident => $op:literal),* $(,)?) => {
        $(pub(super) fn $fn(&mut self, name: &str, x: &str, axis: i64) -> String {
            self.node($op, name, &[x], &[("axis", AttrValue::Int(axis))])
        })*
    };
}

impl Graph {
    pub(super) fn new(elem: DataType) -> Self {
        Graph {
            elem,
            nodes: Msg::default(),
            ops: vec![],
            inits: vec![],
            names: HashSet::from([INPUT.to_string()]),
            used: HashSet::new(),
            consts: BTreeMap::new(),
            p2: None,
        }
    }

    fn fresh(&mut self, base: &str) -> String {
        let mut name = base.to_string();
        let mut n = 1;
        while !self.names.insert(name.clone()) {
            n += 1;
            name = format!("{base}_{n}");
        }
        name
    }

    // Nodes precede all initializers in GraphProto. Encode each once in emission order,
    // keeping only the output names needed by callers and the public op summary.
    pub(super) fn node_n<const N: usize>(
        &mut self,
        op: &'static str,
        name: &str,
        inputs: &[impl AsRef<str>],
        attrs: &[(&str, AttrValue)],
    ) -> [String; N] {
        let outputs =
            std::array::from_fn(
                |i| {
                    if N == 1 { self.fresh(name) } else { self.fresh(&format!("{name}:{i}")) }
                },
            );
        let node = proto::encode_node(op, &format!("{name}/{op}"), inputs, &outputs, attrs);
        self.nodes.msg(1, &node);
        self.ops.push(op.into());
        outputs
    }

    crate::short_fns!(
        pub(super) fn node(&mut self, op: &'static str, name: &str, inputs: &[&str], attrs: &[(&str, AttrValue)]) -> String => { let [out] = self.node_n(op, name, inputs, attrs); out } => "Emit a single-output ONNX node.";
        pub(super) fn op(&mut self, op: &'static str, name: &str, inputs: &[&str]) -> String => self.node(op, name, inputs, &[]) => "Emit a single-output ONNX node without attributes.";
        pub(super) fn is_half(&self) -> bool => self.elem == DataType::Float16 => "Whether the graph uses FP16 weights and activations.";
    );

    fn initializer<const N: usize>(
        &mut self,
        name: &str,
        elem: DataType,
        dims: &[usize],
        values: impl ExactSizeIterator<Item = [u8; N]>,
    ) -> String {
        let name = self.fresh(name);
        let mut tensor = proto::tensor_header(&name, elem, dims, values.len() * N);
        tensor.0.reserve_exact(values.len() * N);
        for value in values {
            tensor.0.extend_from_slice(&value);
        }
        self.inits.push(Init { proto: tensor, weight: None });
        name
    }

    pub(super) fn float_init(&mut self, name: &str, dims: &[usize], data: &[f32]) -> String {
        if self.is_half() {
            let half = data.iter().map(|&v| f16::from_f32(v).to_bits().to_le_bytes());
            self.initializer(name, self.elem, dims, half)
        } else {
            self.f32_init(name, dims, data)
        }
    }

    pub(super) fn f32_init(&mut self, name: &str, dims: &[usize], data: &[f32]) -> String {
        self.initializer(name, DataType::Float, dims, data.iter().copied().map(f32::to_le_bytes))
    }

    pub(super) fn f32_scalar(&mut self, name: &str, val: f32) -> String {
        self.f32_init(name, &[], &[val])
    }

    pub(super) fn i64_const(&mut self, values: &[i64], scalar: bool) -> String {
        let mut key = values.to_vec();
        key.push(scalar as i64);
        if let Some(n) = self.consts.get(&key) {
            return n.clone();
        }
        let tag = values.iter().map(|v| v.to_string().replace('-', "m")).collect::<Vec<_>>().join("_");
        let shape = [values.len()];
        let name = self.initializer(
            &format!("const.i64.{tag}"),
            DataType::Int64,
            if scalar { &[] } else { &shape },
            values.iter().copied().map(i64::to_le_bytes),
        );
        self.consts.insert(key, name.clone());
        name
    }

    pub(super) fn weight(&mut self, name: &str, t: &Tensor) -> Result<String> {
        if !self.used.insert(name.to_string()) {
            return Err(Error::Unsupported(format!("ONNX export: tensor `{name}` mapped twice")));
        }
        // Convert on the CPU, so that a model on any device exports the same bytes.
        let mut data = t.detach().to_device(Device::Cpu)?.to_dtype(DType::F32)?;
        let mut dtype = DType::F32;
        if self.is_half() {
            dtype = DType::F16;
            data = data.to_dtype(dtype)?;
        }
        if self.names.contains(name) {
            return Err(Error::Unsupported(format!("ONNX export: name `{name}` clashes with a graph value")));
        }
        let name = self.fresh(name);
        let bytes = data.numel() * dtype.size_in_bytes();
        let proto = proto::tensor_header(&name, self.elem, data.dims(), bytes);
        self.inits.push(Init { proto, weight: Some(Weight { name: name.clone(), data, dtype, bytes }) });
        Ok(name)
    }

    crate::short_fns!(
        pub(super) fn cast(&mut self, name: &str, x: &str, to: DataType) -> String => self.node("Cast", name, &[x], &[("to", AttrValue::Int(to.code()))]) => "Emit a `Cast` node.";
        pub(super) fn cast_if(&mut self, cond: bool, name: &str, x: &str, to: DataType) -> String => if cond { self.cast(name, x, to) } else { x.to_string() } => "Conditionally emit a `Cast` node.";
        pub(super) fn cast_f32(&mut self, name: &str, x: &str) -> String => self.cast_if(self.is_half(), name, x, DataType::Float) => "Cast to F32 when exporting FP16.";
        pub(super) fn cast_f16(&mut self, name: &str, x: &str) -> String => self.cast_if(self.is_half(), name, x, DataType::Float16) => "Cast to F16 when exporting FP16.";
        pub(super) fn f32_weight(&mut self, name: &str, f32_name: &str, t: &Tensor) -> Result<String> => { let w = self.weight(name, t)?; Ok(self.cast_f32(f32_name, &w)) } => "Emit a weight initializer cast to F32 when exporting FP16.";
    );
    pub(super) fn conv_branch(
        &mut self,
        p: &str,
        c0: &ConvBnAct,
        c1: &ConvBnAct,
        out: &Conv2d,
        x: &str,
        ch: i64,
    ) -> Result<String> {
        let y = self.conv(&format!("{p}.conv0"), c0, x)?;
        let y = self.conv(&format!("{p}.conv1"), c1, &y)?;
        let y = self.conv2d(&format!("{p}.out"), out, &y)?;
        Ok(self.reshape(&format!("{p}.flat"), &y, &[0, ch, -1]))
    }

    pub(super) fn conv2d_inits(&mut self, p: &str, c: &Conv2d) -> Result<ConvInit> {
        Ok(ConvInit {
            cfg: *c.config(),
            weight: self.weight(&format!("{p}.weight"), &c.weight)?,
            bias: c.bias.as_ref().map(|b| self.weight(&format!("{p}.bias"), b)).transpose()?,
        })
    }

    pub(super) fn conv2d_with_inits(&mut self, name: &str, init: &ConvInit, x: &str) -> String {
        let cfg = &init.cfg;
        let (k, s, pd, d) = (cfg.kernel as i64, cfg.stride as i64, cfg.padding as i64, cfg.dilation as i64);
        let a = &[
            ("kernel_shape", ints(&[k, k])),
            ("strides", ints(&[s, s])),
            ("pads", ints(&[pd; 4])),
            ("dilations", ints(&[d, d])),
            ("group", AttrValue::Int(cfg.groups as i64)),
        ];
        let ins = [x, &init.weight, init.bias.as_deref().unwrap_or("")];
        self.node("Conv", name, &ins[..2 + usize::from(init.bias.is_some())], a)
    }

    pub(super) fn conv2d(&mut self, p: &str, c: &Conv2d, x: &str) -> Result<String> {
        let init = self.conv2d_inits(p, c)?;
        Ok(self.conv2d_with_inits(p, &init, x))
    }

    pub(super) fn conv(&mut self, p: &str, c: &ConvBnAct, x: &str) -> Result<String> {
        if c.bn.is_some() {
            return Err(Error::Unsupported(format!(
                "ONNX export: `{p}` still has its BatchNorm (export a fused model)"
            )));
        }
        let y = self.conv2d(&format!("{p}.conv"), &c.conv, x)?;
        self.act(p, c.act, &y)
    }

    // Layer and cast names are part of the exported graph. Only half graphs need the casts.
    pub(super) fn linear_f32(
        &mut self,
        p: &str,
        [layer, input, output]: [&str; 3],
        l: &Linear,
        x: &str,
    ) -> Result<String> {
        let name = format!("{p}.{layer}");
        let half = self.is_half().then(|| self.cast(&format!("{p}.{input}"), x, DataType::Float16));
        let w = self.weight(&format!("{name}.weight"), &l.weight)?;
        let wt = self.transpose(&format!("{name}.w_t"), &w, &[1, 0]);
        let mut y = self.op("MatMul", &format!("{name}.matmul"), &[half.as_deref().unwrap_or(x), &wt]);
        if let Some(b) = &l.bias {
            let b = self.weight(&format!("{name}.bias"), b)?;
            y = self.add(&name, &y, &b);
        }
        if self.is_half() {
            y = self.cast(&format!("{p}.{output}"), &y, DataType::Float);
        }
        Ok(y)
    }

    pub(super) fn act(&mut self, p: &str, act: Activation, x: &str) -> Result<String> {
        Ok(match act {
            Activation::Identity => x.to_string(),
            Activation::Silu => {
                let s = self.op("Sigmoid", &format!("{p}.sigmoid"), &[x]);
                self.mul(&format!("{p}.silu"), x, &s)
            }
            Activation::Relu => self.op("Relu", &format!("{p}.relu"), &[x]),
            Activation::LeakyRelu(a) => {
                self.node("LeakyRelu", &format!("{p}.leaky_relu"), &[x], &[("alpha", AttrValue::Float(a))])
            }
            Activation::Sigmoid => self.op("Sigmoid", &format!("{p}.sigmoid"), &[x]),
            Activation::Tanh => self.op("Tanh", &format!("{p}.tanh"), &[x]),
            Activation::Hardswish => self.op("HardSwish", &format!("{p}.hardswish"), &[x]),
            Activation::Gelu => {
                return Err(Error::Unsupported(format!(
                    "ONNX export (opset {OPSET}): `{p}` uses Activation::Gelu, which is not supported"
                )));
            }
        })
    }

    crate::short_fns!(
        pub(super) fn concat(&mut self, name: &str, xs: &[impl AsRef<str>], axis: i64) -> String => { let [out] = self.node_n("Concat", name, xs, &[("axis", AttrValue::Int(axis))]); out } => "Emit a `Concat` node.";
        pub(super) fn slice_axis(&mut self, name: &str, x: &str, axis: i64, start: i64, end: i64) -> String => { let (starts, ends, axes) = (self.i64_const(&[start], false), self.i64_const(&[end], false), self.i64_const(&[axis], false)); self.op("Slice", name, &[x, &starts, &ends, &axes]) } => "Emit a 1-axis `Slice` node.";
        pub(super) fn reshape(&mut self, name: &str, x: &str, shape: &[i64]) -> String => { let s = self.i64_const(shape, false); self.op("Reshape", name, &[x, &s]) } => "Emit a `Reshape` node.";
        pub(super) fn transpose(&mut self, name: &str, x: &str, perm: &[i64]) -> String => self.node("Transpose", name, &[x], &[("perm", ints(perm))]) => "Emit a `Transpose` node.";
        pub(super) fn reduce_mean(&mut self, name: &str, x: &str, axes: &[i64], keepdims: bool) -> String => self.node("ReduceMean", name, &[x], &[("axes", ints(axes)), ("keepdims", AttrValue::Int(i64::from(keepdims)))]) => "Emit a `ReduceMean` node.";
        pub(super) fn reduce_sum(&mut self, name: &str, x: &str, axes: &[i64], keepdims: bool) -> String => { let ax = self.i64_const(axes, false); self.node("ReduceSum", name, &[x, &ax], &[("keepdims", AttrValue::Int(i64::from(keepdims)))]) } => "Emit a `ReduceSum` node.";
        pub(super) fn maxpool(&mut self, name: &str, x: &str, k: i64, pad: i64) -> String => self.node("MaxPool", name, &[x], &[("kernel_shape", ints(&[k, k])), ("strides", ints(&[1, 1])), ("pads", ints(&[pad; 4]))]) => "Emit a `MaxPool` node.";
        pub(super) fn unsqueeze(&mut self, name: &str, x: &str, axis: i64) -> String => { let ax = self.i64_const(&[axis], false); self.op("Unsqueeze", name, &[x, &ax]) } => "Emit an `Unsqueeze` node.";
    );

    pub(super) fn split_n<const N: usize>(
        &mut self,
        name: &str,
        x: &str,
        sizes: &[i64; N],
        axis: i64,
    ) -> [String; N] {
        let s = self.i64_const(sizes, false);
        self.node_n("Split", name, &[x, &s], &[("axis", AttrValue::Int(axis))])
    }
    graph_axis_ops!(softmax => "Softmax", log_softmax => "LogSoftmax");
    graph_bin_ops!(add => "Add", sub => "Sub", mul => "Mul", div => "Div");

    pub(super) fn detector_body(
        &mut self,
        d: &crate::model::Detector,
        x: &str,
        project_neck: bool,
    ) -> Result<[String; 3]> {
        match d {
            crate::model::Detector::V1(m) => self.body(m, x, project_neck),
            crate::model::Detector::V2(m) => self.body_v2(m, x, project_neck),
        }
    }

    pub(super) fn detector_body_and_head(
        &mut self,
        d: &crate::model::Detector,
        x: &str,
        project_neck: bool,
        are_outputs: bool,
    ) -> Result<([String; 3], super::HeadNames)> {
        let feats = self.detector_body(d, x, project_neck)?;
        let head = match d {
            crate::model::Detector::V1(m) => self.head(m, &feats, are_outputs)?,
            crate::model::Detector::V2(m) => self.head_v2(m, &feats, are_outputs)?,
        };
        Ok((feats, head))
    }

    pub(super) fn finish(
        self,
        input: OnnxValue,
        outputs: Vec<OnnxValue>,
        metadata: BTreeMap<String, String>,
    ) -> Result<super::OnnxExport> {
        let mut graph = self.nodes;
        graph.string(2, "folo");
        let mut graph_len = graph.0.len();
        // Know every length first, then copy each weight once into a buffer of the final size.
        let mut headers = Vec::with_capacity(self.inits.len());
        for init in &self.inits {
            let raw = init.weight.as_ref().map_or(0, |w| w.bytes);
            let mut header = Msg::default();
            header.msg_header(5, init.proto.0.len() + raw);
            graph_len += header.0.len() + init.proto.0.len() + raw;
            headers.push(header);
        }
        let mut values = Msg::default();
        values.msg(11, &proto::value_info(&input.name, self.elem, &input.shape));
        for o in &outputs {
            let elem = if o.dtype == DataType::Float.name() { DataType::Float } else { self.elem };
            values.msg(12, &proto::value_info(&o.name, elem, &o.shape));
        }
        graph_len += values.0.len();

        let mut model = Msg::default();
        model
            .int(1, IR_VERSION)
            .string(2, "folo")
            .string(3, env!("CARGO_PKG_VERSION"))
            .string(4, "ai.folo")
            .int(5, 1)
            .string(6, "FOLO detector exported by `folo export --format onnx` (docs/CLI.md)");
        let mut opset = Msg::default();
        opset.string(1, "").int(2, OPSET);
        model.msg(8, &opset);
        for (k, v) in &metadata {
            let mut e = Msg::default();
            e.string(1, k).string(2, v);
            model.msg(14, &e);
        }
        model.msg_header(7, graph_len);
        let mut bytes = model.0;
        let end = bytes.len() + graph_len;
        bytes.reserve_exact(graph_len);
        bytes.extend_from_slice(&graph.0);
        for (header, init) in headers.iter().zip(&self.inits) {
            bytes.extend_from_slice(&header.0);
            bytes.extend_from_slice(&init.proto.0);
            if let Some(weight) = &init.weight {
                weight.append_to(&mut bytes)?;
            }
        }
        bytes.extend_from_slice(&values.0);
        assert_eq!(bytes.len(), end, "ONNX export: the lengths in the file do not match its data");
        Ok(super::OnnxExport {
            bytes,
            inputs: vec![input],
            outputs,
            ops: self.ops,
            initializers: self.inits.len(),
            metadata,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_are_written_like_nested_messages() {
        let special =
            [0.0, -0.0, 1.0, f32::NAN, f32::INFINITY, -f32::INFINITY, 1e-7, -3e-5, 65_519.0, 65_520.0];
        let row = Tensor::from_vec(special.to_vec(), [2, 5]).unwrap();
        let half = row.to_dtype(DType::F16).unwrap();
        let mut weights = [
            ("row", row.clone()),
            ("column", row.transpose(0, 1).unwrap()),
            ("empty", Tensor::from_vec(Vec::<f32>::new(), [0, 3]).unwrap()),
            ("scalar", Tensor::from_vec(vec![2.5f32], &[] as &[usize]).unwrap()),
            ("second", row.narrow(0, 1, 1).unwrap()),
            ("half", half.clone()),
            ("half_column", half.transpose(0, 1).unwrap()),
        ]
        .map(|(n, t)| (n.to_string(), t))
        .to_vec();
        for n in [31, 32, 63, 64, 4095, 4096, 8191, 8192] {
            weights.push((format!("n{n}"), Tensor::arange(0.0, n as f32, 1.0).unwrap()));
        }
        for elem in [DataType::Float, DataType::Float16] {
            let val = |n: &str| OnnxValue { name: n.into(), dtype: elem.name(), shape: vec![] };
            let mut g = Graph::new(elem);
            let y = g.op("Relu", "relu", &[INPUT]);
            let mut expected = Msg(g.nodes.0.clone());
            expected.string(2, "folo");
            g.i64_const(&[3, -1], false);
            expected.msg(
                5,
                &proto::tensor(
                    "const.i64.3_m1",
                    DataType::Int64,
                    &[2],
                    &[3i64, -1].map(i64::to_le_bytes).concat(),
                ),
            );
            for (name, t) in &weights {
                assert_eq!(g.weight(name, t).unwrap(), *name);
                let vs = t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
                let raw: Vec<u8> = if elem == DataType::Float {
                    vs.iter().flat_map(|v| v.to_le_bytes()).collect()
                } else {
                    vs.iter().flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes()).collect()
                };
                expected.msg(5, &proto::tensor(name, elem, t.dims(), &raw));
            }
            assert!(g.weight("row", &row).unwrap_err().to_string().contains("mapped twice"));
            assert!(g.weight(&y, &row).unwrap_err().to_string().contains("clashes"));
            expected
                .msg(11, &proto::value_info("in", elem, &[]))
                .msg(12, &proto::value_info("out", elem, &[]));
            let export = g.finish(val("in"), vec![val("out")], BTreeMap::new()).unwrap();
            assert_eq!(export.initializers, 1 + weights.len());
            let mut header = Msg::default();
            header.msg_header(7, expected.0.len());
            assert!(export.bytes.ends_with(&[header.0, expected.0].concat()), "{elem:?}");
        }
    }

    #[test]
    fn a_weight_converted_during_the_export_is_an_error() {
        let export = |elem: DataType, to: Option<DType>| {
            let w = Tensor::arange(0.0, 8.0, 1.0).unwrap();
            let mut g = Graph::new(elem);
            g.weight("w", &w).unwrap();
            if let Some(dt) = to {
                w.to_dtype_(dt).unwrap();
            }
            let v = OnnxValue { name: "x".into(), dtype: elem.name(), shape: vec![] };
            g.finish(v, vec![], BTreeMap::new()).map(|e| e.bytes)
        };
        for dt in [DType::F16, DType::U32] {
            let err = export(DataType::Float, Some(dt)).unwrap_err().to_string();
            assert!(err.contains("`w` changed during the export"), "{err}");
            assert_eq!(
                export(DataType::Float16, Some(dt)).unwrap(),
                export(DataType::Float16, None).unwrap()
            );
        }
    }
}
