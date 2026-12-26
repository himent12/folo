//! ONNX graph builder: value names, nodes, initializers, layer helpers, and `ModelProto` encoding.

use std::collections::{BTreeMap, HashSet};

use folo_core::{DType, Tensor, f16};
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

pub(super) struct Graph {
    pub(super) elem: DataType,
    nodes: Msg,
    ops: Vec<String>,
    inits: Vec<Msg>,
    names: HashSet<String>,
    pub(super) used: HashSet<String>,
    consts: BTreeMap<Vec<i64>, String>,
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

    pub(super) fn node(
        &mut self,
        op: &'static str,
        name: &str,
        inputs: &[&str],
        attrs: &[(&str, AttrValue)],
    ) -> String {
        let [out] = self.node_n(op, name, inputs, attrs);
        out
    }

    pub(super) fn op(&mut self, op: &'static str, name: &str, inputs: &[&str]) -> String {
        self.node(op, name, inputs, &[])
    }

    pub(super) fn is_half(&self) -> bool {
        self.elem == DataType::Float16
    }

    fn initializer<const N: usize>(
        &mut self,
        name: &str,
        elem: DataType,
        dims: &[usize],
        values: impl ExactSizeIterator<Item = [u8; N]>,
    ) -> String {
        let name = self.fresh(name);
        let mut tensor = proto::tensor_header(&name, elem, dims, values.len() * N);
        for value in values {
            tensor.0.extend_from_slice(&value);
        }
        self.inits.push(tensor);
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
        let data = t.to_dtype(DType::F32)?.to_vec::<f32>()?;
        if self.names.contains(name) {
            return Err(Error::Unsupported(format!("ONNX export: name `{name}` clashes with a graph value")));
        }
        Ok(self.float_init(name, t.dims(), &data))
    }

    pub(super) fn cast(&mut self, name: &str, x: &str, to: DataType) -> String {
        self.node("Cast", name, &[x], &[("to", AttrValue::Int(to.code()))])
    }

    pub(super) fn cast_if(&mut self, cond: bool, name: &str, x: &str, to: DataType) -> String {
        if cond { self.cast(name, x, to) } else { x.to_string() }
    }

    pub(super) fn cast_if_half(&mut self, name: &str, x: &str, to: DataType) -> String {
        self.cast_if(self.is_half(), name, x, to)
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

    pub(super) fn concat(&mut self, name: &str, xs: &[impl AsRef<str>], axis: i64) -> String {
        let [out] = self.node_n("Concat", name, xs, &[("axis", AttrValue::Int(axis))]);
        out
    }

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

    pub(super) fn slice_axis(&mut self, name: &str, x: &str, axis: i64, start: i64, end: i64) -> String {
        let (starts, ends, axes) =
            (self.i64_const(&[start], false), self.i64_const(&[end], false), self.i64_const(&[axis], false));
        self.op("Slice", name, &[x, &starts, &ends, &axes])
    }

    pub(super) fn reshape(&mut self, name: &str, x: &str, shape: &[i64]) -> String {
        let s = self.i64_const(shape, false);
        self.op("Reshape", name, &[x, &s])
    }

    pub(super) fn transpose(&mut self, name: &str, x: &str, perm: &[i64]) -> String {
        self.node("Transpose", name, &[x], &[("perm", ints(perm))])
    }

    pub(super) fn softmax(&mut self, name: &str, x: &str, axis: i64) -> String {
        self.node("Softmax", name, &[x], &[("axis", AttrValue::Int(axis))])
    }

    pub(super) fn log_softmax(&mut self, name: &str, x: &str, axis: i64) -> String {
        self.node("LogSoftmax", name, &[x], &[("axis", AttrValue::Int(axis))])
    }

    pub(super) fn reduce_mean(&mut self, name: &str, x: &str, axes: &[i64], keepdims: bool) -> String {
        self.node(
            "ReduceMean",
            name,
            &[x],
            &[("axes", ints(axes)), ("keepdims", AttrValue::Int(i64::from(keepdims)))],
        )
    }

    pub(super) fn reduce_sum(&mut self, name: &str, x: &str, axes: &[i64], keepdims: bool) -> String {
        let ax = self.i64_const(axes, false);
        self.node("ReduceSum", name, &[x, &ax], &[("keepdims", AttrValue::Int(i64::from(keepdims)))])
    }

    pub(super) fn maxpool(&mut self, name: &str, x: &str, k: i64, pad: i64) -> String {
        self.node(
            "MaxPool",
            name,
            &[x],
            &[("kernel_shape", ints(&[k, k])), ("strides", ints(&[1, 1])), ("pads", ints(&[pad; 4]))],
        )
    }

    pub(super) fn unsqueeze(&mut self, name: &str, x: &str, axis: i64) -> String {
        let ax = self.i64_const(&[axis], false);
        self.op("Unsqueeze", name, &[x, &ax])
    }

    pub(super) fn add(&mut self, name: &str, a: &str, b: &str) -> String {
        self.op("Add", name, &[a, b])
    }

    pub(super) fn sub(&mut self, name: &str, a: &str, b: &str) -> String {
        self.op("Sub", name, &[a, b])
    }

    pub(super) fn mul(&mut self, name: &str, a: &str, b: &str) -> String {
        self.op("Mul", name, &[a, b])
    }

    pub(super) fn div(&mut self, name: &str, a: &str, b: &str) -> String {
        self.op("Div", name, &[a, b])
    }

    pub(super) fn finish(
        self,
        input: OnnxValue,
        outputs: Vec<OnnxValue>,
        metadata: BTreeMap<String, String>,
    ) -> super::OnnxExport {
        let initializers = self.inits.len();
        let mut graph = self.nodes;
        graph.string(2, "folo");
        graph.0.reserve(self.inits.iter().map(|t| t.0.len() + 10).sum());
        for t in self.inits {
            graph.msg(5, &t);
        }
        graph.msg(11, &proto::value_info(&input.name, self.elem, &input.shape));
        for o in &outputs {
            let elem = if o.dtype == DataType::Float.name() { DataType::Float } else { self.elem };
            graph.msg(12, &proto::value_info(&o.name, elem, &o.shape));
        }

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
        model.msg_header(7, graph.0.len());
        let mut bytes = model.0;
        bytes.reserve_exact(graph.0.len());
        bytes.extend_from_slice(&graph.0);
        super::OnnxExport { bytes, inputs: vec![input], outputs, ops: self.ops, initializers, metadata }
    }
}
