//! ONNX graph builder: value names, nodes, initializers, layer helpers, and `ModelProto` encoding.

use std::collections::{BTreeMap, HashSet};

use folo_core::{DType, Tensor, f16};
use folo_nn::{Activation, Conv2d, ConvBnAct, Linear};

use super::proto::{self, AttrValue, DataType, Msg};
use super::{INPUT, IR_VERSION, OPSET, OnnxValue};
use crate::{Error, Result};

pub(super) struct Node {
    pub(super) op: &'static str,
    name: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: Vec<(String, AttrValue)>,
}

pub(super) fn attrs<const N: usize>(a: [(&str, AttrValue); N]) -> Vec<(String, AttrValue)> {
    a.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

pub(super) fn ints(v: &[i64]) -> AttrValue {
    AttrValue::Ints(v.to_vec())
}

pub(super) struct Graph {
    pub(super) elem: DataType,
    pub(super) nodes: Vec<Node>,
    pub(super) inits: Vec<Msg>,
    names: HashSet<String>,
    pub(super) used: HashSet<String>,
    consts: BTreeMap<Vec<i64>, String>,
}

impl Graph {
    pub(super) fn new(elem: DataType) -> Self {
        Graph {
            elem,
            nodes: vec![],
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

    pub(super) fn node_n(
        &mut self,
        op: &'static str,
        name: &str,
        inputs: &[&str],
        attrs: Vec<(String, AttrValue)>,
        n_out: usize,
    ) -> Vec<String> {
        let outputs = if n_out == 1 {
            vec![self.fresh(name)]
        } else {
            (0..n_out).map(|i| self.fresh(&format!("{name}:{i}"))).collect()
        };
        self.nodes.push(Node {
            op,
            name: format!("{name}/{op}"),
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: outputs.clone(),
            attrs,
        });
        outputs
    }

    pub(super) fn node(
        &mut self,
        op: &'static str,
        name: &str,
        inputs: &[&str],
        attrs: Vec<(String, AttrValue)>,
    ) -> String {
        self.node_n(op, name, inputs, attrs, 1).remove(0)
    }

    pub(super) fn op(&mut self, op: &'static str, name: &str, inputs: &[&str]) -> String {
        self.node(op, name, inputs, vec![])
    }

    pub(super) fn is_half(&self) -> bool {
        self.elem == DataType::Float16
    }

    fn init_f32(&mut self, name: &str, elem: DataType, dims: &[usize], data: &[f32]) -> String {
        let name = self.fresh(name);
        let raw: Vec<u8> = match elem {
            DataType::Float16 => {
                data.iter().flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes()).collect()
            }
            _ => data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        self.inits.push(proto::tensor(&name, elem, dims, &raw));
        name
    }

    pub(super) fn float_init(&mut self, name: &str, dims: &[usize], data: &[f32]) -> String {
        self.init_f32(name, self.elem, dims, data)
    }

    pub(super) fn f32_init(&mut self, name: &str, dims: &[usize], data: &[f32]) -> String {
        self.init_f32(name, DataType::Float, dims, data)
    }

    pub(super) fn i64_const(&mut self, values: &[i64], scalar: bool) -> String {
        let mut key = values.to_vec();
        key.push(scalar as i64);
        if let Some(n) = self.consts.get(&key) {
            return n.clone();
        }
        let tag = values.iter().map(|v| v.to_string().replace('-', "m")).collect::<Vec<_>>().join("_");
        let name = self.fresh(&format!("const.i64.{tag}"));
        let (raw, shape): (Vec<u8>, _) =
            (values.iter().flat_map(|v| v.to_le_bytes()).collect(), [values.len()]);
        self.inits.push(proto::tensor(&name, DataType::Int64, if scalar { &[] } else { &shape }, &raw));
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
        self.node("Cast", name, &[x], attrs([("to", AttrValue::Int(to.code()))]))
    }

    pub(super) fn cast_if(&mut self, cond: bool, name: &str, x: &str, to: DataType) -> String {
        if cond { self.cast(name, x, to) } else { x.to_string() }
    }

    pub(super) fn cast_if_half(&mut self, name: &str, x: &str, to: DataType) -> String {
        self.cast_if(self.is_half(), name, x, to)
    }

    pub(super) fn conv2d_inits(&mut self, p: &str, c: &Conv2d) -> Result<(String, Option<String>)> {
        let w = self.weight(&format!("{p}.weight"), &c.weight)?;
        let b = c.bias.as_ref().map(|b| self.weight(&format!("{p}.bias"), b)).transpose()?;
        Ok((w, b))
    }

    pub(super) fn conv2d_with_inits(
        &mut self,
        name: &str,
        cfg: &folo_nn::Conv2dConfig,
        w: &str,
        b: Option<&str>,
        x: &str,
    ) -> String {
        let (k, s, pd, d) = (cfg.kernel as i64, cfg.stride as i64, cfg.padding as i64, cfg.dilation as i64);
        let a = attrs([
            ("kernel_shape", ints(&[k, k])),
            ("strides", ints(&[s, s])),
            ("pads", ints(&[pd; 4])),
            ("dilations", ints(&[d, d])),
            ("group", AttrValue::Int(cfg.groups as i64)),
        ]);
        let ins = [x, w, b.unwrap_or("")];
        self.node("Conv", name, &ins[..2 + usize::from(b.is_some())], a)
    }

    pub(super) fn conv2d(&mut self, p: &str, c: &Conv2d, x: &str) -> Result<String> {
        let (w, b) = self.conv2d_inits(p, c)?;
        Ok(self.conv2d_with_inits(p, c.config(), &w, b.as_deref(), x))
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

    pub(super) fn linear(&mut self, p: &str, l: &Linear, x: &str) -> Result<String> {
        let w = self.weight(&format!("{p}.weight"), &l.weight)?;
        let wt = self.transpose(&format!("{p}.w_t"), &w, &[1, 0]);
        let y = self.op("MatMul", &format!("{p}.matmul"), &[x, &wt]);
        Ok(match &l.bias {
            Some(b) => {
                let b = self.weight(&format!("{p}.bias"), b)?;
                self.add(p, &y, &b)
            }
            None => y,
        })
    }

    pub(super) fn linear_f32(
        &mut self,
        p: &str,
        l: &Linear,
        x: &str,
        in_name: &str,
        out_name: &str,
    ) -> Result<String> {
        let inp = self.cast_if_half(in_name, x, DataType::Float16);
        let out = self.linear(p, l, &inp)?;
        Ok(self.cast_if_half(out_name, &out, DataType::Float))
    }

    pub(super) fn act(&mut self, p: &str, act: Activation, x: &str) -> Result<String> {
        Ok(match act {
            Activation::Identity => x.to_string(),
            Activation::Silu => {
                let s = self.op("Sigmoid", &format!("{p}.sigmoid"), &[x]);
                self.mul(&format!("{p}.silu"), x, &s)
            }
            Activation::Relu => self.op("Relu", &format!("{p}.relu"), &[x]),
            Activation::LeakyRelu(a) => self.node(
                "LeakyRelu",
                &format!("{p}.leaky_relu"),
                &[x],
                attrs([("alpha", AttrValue::Float(a))]),
            ),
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

    pub(super) fn concat(&mut self, name: &str, xs: &[&str], axis: i64) -> String {
        self.node("Concat", name, xs, attrs([("axis", AttrValue::Int(axis))]))
    }

    pub(super) fn concat_owned(&mut self, name: &str, xs: &[String], axis: i64) -> String {
        let refs: Vec<&str> = xs.iter().map(String::as_str).collect();
        self.concat(name, &refs, axis)
    }

    pub(super) fn split(&mut self, name: &str, x: &str, sizes: &[i64], axis: i64) -> Vec<String> {
        let s = self.i64_const(sizes, false);
        self.node_n("Split", name, &[x, &s], attrs([("axis", AttrValue::Int(axis))]), sizes.len())
    }

    pub(super) fn split_n<const N: usize>(
        &mut self,
        name: &str,
        x: &str,
        sizes: &[i64; N],
        axis: i64,
    ) -> [String; N] {
        self.split(name, x, sizes, axis).try_into().expect("split count matches")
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
        self.node("Transpose", name, &[x], attrs([("perm", ints(perm))]))
    }

    pub(super) fn softmax(&mut self, name: &str, x: &str, axis: i64) -> String {
        self.node("Softmax", name, &[x], attrs([("axis", AttrValue::Int(axis))]))
    }

    pub(super) fn log_softmax(&mut self, name: &str, x: &str, axis: i64) -> String {
        self.node("LogSoftmax", name, &[x], attrs([("axis", AttrValue::Int(axis))]))
    }

    pub(super) fn reduce_sum(&mut self, name: &str, x: &str, axes: &[i64], keepdims: bool) -> String {
        let ax = self.i64_const(axes, false);
        self.node("ReduceSum", name, &[x, &ax], attrs([("keepdims", AttrValue::Int(i64::from(keepdims)))]))
    }

    pub(super) fn maxpool(&mut self, name: &str, x: &str, k: i64, pad: i64) -> String {
        self.node(
            "MaxPool",
            name,
            &[x],
            attrs([("kernel_shape", ints(&[k, k])), ("strides", ints(&[1, 1])), ("pads", ints(&[pad; 4]))]),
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
        input: &OnnxValue,
        outputs: &[OnnxValue],
        metadata: &BTreeMap<String, String>,
    ) -> Vec<u8> {
        let mut graph = Msg::default();
        for n in &self.nodes {
            graph.msg(1, &proto::node(n.op, &n.name, &n.inputs, &n.outputs, &n.attrs));
        }
        graph.string(2, "folo");
        graph.0.reserve(self.inits.iter().map(|t| t.0.len() + 10).sum());
        for t in self.inits {
            graph.msg(5, &t);
        }
        graph.msg(11, &proto::value_info(&input.name, self.elem, &input.shape));
        for o in outputs {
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
        for (k, v) in metadata {
            let mut e = Msg::default();
            e.string(1, k).string(2, v);
            model.msg(14, &e);
        }
        model.msg_header(7, graph.0.len());
        let mut bytes = model.0;
        bytes.reserve_exact(graph.0.len());
        bytes.extend_from_slice(&graph.0);
        bytes
    }
}
