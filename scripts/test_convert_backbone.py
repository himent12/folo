"""Offline unit tests for `convert_backbone.py` (NumPy only, synthetic checkpoints)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ImportError as err:  # `wheels.yml` runs this folder without NumPy; the engine job of `ci.yml` has it
    raise unittest.SkipTest("needs NumPy") from err

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import convert_backbone as conv  # noqa: E402

GOLDEN = _HERE.parent / "crates/folo-vision/tests/golden/convnext_t-names.txt"
DIMS, DEPTHS = (4, 8, 12, 16), (1, 2, 1, 1)


def synthetic(fmt: str, dims=DIMS, depths=DEPTHS) -> dict[str, np.ndarray]:
    """A ConvNeXt checkpoint with the published names of `fmt`, written out independently of the converter."""
    rng = np.random.default_rng(7)
    state: dict[str, np.ndarray] = {}

    def add(name: str, *shape: int) -> None:
        state[name] = rng.standard_normal(shape).astype("<f4")

    def pair(name: str, *shape: int) -> None:
        add(f"{name}.weight", *shape)
        add(f"{name}.bias", shape[0])

    hf = fmt == "hf"
    pair("convnext.embeddings.patch_embeddings" if hf else "stem.0", dims[0], 3, 4, 4)
    pair("convnext.embeddings.layernorm" if hf else "stem.1", dims[0])
    for k, (d, n) in enumerate(zip(dims, depths)):
        stage = f"convnext.encoder.stages.{k}" if hf else f"stages.{k}"
        if k > 0:
            down = f"{stage}.downsampling_layer" if hf else f"{stage}.downsample"
            pair(f"{down}.0", dims[k - 1])
            pair(f"{down}.1", d, dims[k - 1], 2, 2)
        for j in range(n):
            p = f"{stage}.layers.{j}" if hf else f"{stage}.blocks.{j}"
            pair(f"{p}.dwconv" if hf else f"{p}.conv_dw", d, 1, 7, 7)
            pair(f"{p}.layernorm" if hf else f"{p}.norm", d)
            pair(f"{p}.pwconv1" if hf else f"{p}.mlp.fc1", 4 * d, d)
            pair(f"{p}.pwconv2" if hf else f"{p}.mlp.fc2", d, 4 * d)
            add(f"{p}.layer_scale_parameter" if hf else f"{p}.gamma", d)
    pair("convnext.layernorm" if hf else "head.norm", dims[3])
    pair("classifier" if hf else "head.fc", 10, dims[3])
    return state


def temp_dir() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="folo-convert-test-", dir=os.environ.get("FOLO_TEST_TMP") or None)


def convert(state, **kwargs):
    return conv.convert_convnext_state_dict(state, dims=DIMS, depths=DEPTHS, **kwargs)


class TestConvNeXt(unittest.TestCase):
    def test_names_and_shapes_equal_the_rust_model(self):
        rows = (re.fullmatch(r"(\S+) \[(.*)\]", line) for line in GOLDEN.read_text().splitlines())
        rust = {m[1]: tuple(map(int, m[2].split(", "))) for m in rows}
        laterals = {n for n in rust if re.match(r"backbone\.cnx_p[2-5]\.", n)}
        self.assertEqual(len(laterals), 20)
        spec = conv.CONVNEXT_SPECS["convnext_t"]
        want = {n: s for n, s in rust.items() if n not in laterals}
        self.assertEqual(conv.expected_shapes(spec["dims"], spec["depths"]), want)

    def test_both_layouts_map_every_tensor(self):
        hf, timm = synthetic("hf"), synthetic("timm")
        a, b = convert(hf, fold_norm=False), convert(timm, fold_norm=False)
        self.assertEqual(a.keys(), conv.expected_shapes(DIMS, DEPTHS).keys())
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)
        for folo, source in {
            "cnx_stem.conv.weight": "embeddings.patch_embeddings.weight",
            "cnx_stem.norm.bias": "embeddings.layernorm.bias",
            "cnx_down1.norm.weight": "encoder.stages.1.downsampling_layer.0.weight",
            "cnx_down3.conv.weight": "encoder.stages.3.downsampling_layer.1.weight",
            "cnx_stage1.block1.gamma": "encoder.stages.1.layers.1.layer_scale_parameter",
            "cnx_stage2.block0.pwconv2.bias": "encoder.stages.2.layers.0.pwconv2.bias",
            "cnx_norm.weight": "layernorm.weight",
        }.items():
            np.testing.assert_array_equal(a[f"backbone.{folo}"], hf[f"convnext.{source}"], err_msg=folo)

    def test_fold_norm_equals_normalizing_the_input(self):
        state = synthetic("timm")
        mean, std = (0.4, 0.5, 0.6), (0.2, 0.25, 0.3)
        raw, folded = convert(state, fold_norm=False), convert(state, mean=mean, std=std)
        x = np.random.default_rng(1).random((3, 4, 4))
        z = (x - np.reshape(mean, (3, 1, 1))) / np.reshape(std, (3, 1, 1))

        def stem(tensors, patch):
            w, b = (tensors[f"backbone.cnx_stem.conv.{leaf}"] for leaf in ("weight", "bias"))
            return np.einsum("ocij,cij->o", w, patch) + b

        np.testing.assert_allclose(stem(folded, x), stem(raw, z), rtol=1e-4, atol=1e-4)

    def test_mismatches_are_rejected(self):
        def edited(**changes):
            state = synthetic("timm")
            for key, value in changes.items():
                state.pop(key) if value is None else state.update({key: value})
            return state

        cases = {
            "missing": edited(**{"stages.1.blocks.1.gamma": None}),
            "unexpected": edited(**{"stages.0.blocks.9.gamma": np.ones(4, "<f4")}),
            "has shape": edited(**{"stem.1.weight": np.ones(5, "<f4")}),
            "NaN or Inf": edited(**{"stem.1.weight": np.full(4, np.nan, "<f4")}),
            "Unrecognized": {"patch_embed.proj.weight": np.ones(1, "<f4")},
        }
        for message, state in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                convert(state)
        with self.assertRaisesRegex(ValueError, "does not match `convnext_s`"):
            conv.convert_convnext_state_dict(synthetic("hf"), backbone="convnext_s")

    def test_a_name_with_and_without_the_prefix_is_rejected(self):
        state = synthetic("hf")
        name = "embeddings.patch_embeddings.weight"
        state[name] = np.zeros_like(state[f"convnext.{name}"])
        for order in (state, dict(reversed(state.items()))):
            with self.assertRaisesRegex(ValueError, f"`{name}` twice"):
                convert(order)


class TestCommandLine(unittest.TestCase):
    def run_main(self, *argv: str) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(conv.main(list(argv)), 0)
        return stdout.getvalue()

    def test_convnext_file(self):
        small = mock.patch.dict(conv.CONVNEXT_SPECS["convnext_t"], {"dims": DIMS, "depths": DEPTHS})
        with small, temp_dir() as tmp:
            src, out = Path(tmp) / "model.safetensors", Path(tmp) / "out.folo"
            conv.vit.write_folo_safetensors(src, {}, synthetic("hf"))
            (Path(tmp) / "config.json").write_text(
                json.dumps({"pretrained_cfg": {"mean": [0.1, 0.2, 0.3], "std": [0.5, 0.5, 0.5]}})
            )
            args = ("--backbone", "convnext_t", "--checkpoint", str(src), "--output", str(out))
            self.run_main(*args, "--license", "MIT")
            meta, tensors = conv.vit.read_safetensors_numpy(out)
            with self.assertRaises(FileExistsError):
                self.run_main(*args)
            self.run_main(*args, "--overwrite", "--scale", "m")
            again, _ = conv.vit.read_safetensors_numpy(out)
        cfg = json.loads(meta["folo.config"])
        self.assertEqual((cfg["convnext_backbone"], cfg["scale"], cfg["spec"]), ("convnext_t", "s", 3))
        self.assertNotIn("vit_backbone", cfg)
        self.assertEqual(meta["folo.source_license"], "MIT")
        self.assertEqual(json.loads(meta["folo.norm_mean"]), [0.1, 0.2, 0.3])
        self.assertEqual(meta["folo.source_model"], "model.safetensors")
        self.assertEqual({n: t.shape for n, t in tensors.items()}, conv.expected_shapes(DIMS, DEPTHS))
        self.assertEqual((again["folo.arch"], again["folo.source_license"]), ("folo2-m", "unknown"))

    def test_only_a_standard_file_name_uses_the_configs_beside_it(self):
        small = mock.patch.dict(conv.CONVNEXT_SPECS["convnext_t"], {"dims": DIMS, "depths": DEPTHS})
        with small, temp_dir() as tmp:
            config = {"image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0], "do_normalize": True}
            (Path(tmp) / "preprocessor_config.json").write_text(json.dumps(config))
            out = Path(tmp) / "out.folo"
            for name, options, mean, source in (
                ("model.safetensors", (), (0.0, 0.0, 0.0), "the checkpoint's config"),
                ("mine.safetensors", (), conv.vit.IMAGENET_MEAN, "the default"),
                ("mine.safetensors", ("--norm-mean", "0.1,0.2,0.3"), (0.1, 0.2, 0.3), "--norm-mean"),
            ):
                with self.subTest(name=name, options=options):
                    conv.vit.write_folo_safetensors(Path(tmp) / name, {}, synthetic("hf"), overwrite=True)
                    args = ("--backbone", "convnext_t", "--checkpoint", str(Path(tmp) / name))
                    text = self.run_main(*args, "--output", str(out), "--overwrite", *options)
                    self.assertIn(f"mean {list(mean)} from {source},", text)
                    meta, _ = conv.vit.read_safetensors_numpy(out)
                    self.assertEqual(json.loads(meta["folo.norm_mean"]), list(mean))

    def test_vit_metadata_and_source_checks(self):
        for backbone in ("dinov2_s_reg4", "dinov2_b_reg4", "dinov2_l_reg4"):
            cfg = json.loads(conv.build_metadata(backbone)["folo.config"])
            self.assertEqual(cfg["vit_backbone"], backbone)
            self.assertNotIn("convnext_backbone", cfg)
        state = {f"dinov2.encoder.layer.{i}.norm1.weight": np.ones(1) for i in range(12)}
        conv.check_vit_source(state, "dinov2_s")
        with self.assertRaisesRegex(ValueError, "no register tokens"):
            conv.check_vit_source(state, "dinov2_s_reg4")
        state["dinov2.embeddings.register_tokens"] = np.ones(1)
        conv.check_vit_source(state, "dinov2_s_reg4")
        for wrong in ("dinov2_s", "dinov2_l_reg4"):
            with self.assertRaisesRegex(ValueError, "does not match"):
                conv.check_vit_source(state, wrong)

    def test_license_needs_a_local_file(self):
        argv = ["--backbone", "convnext_t", "--output", "x.folo", "--license", "MIT"]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            conv.parse_args(argv)

    def test_a_download_needs_exactly_one_accepted_license_at_a_pinned_revision(self):
        with temp_dir() as tmp:
            (Path(tmp) / "model.safetensors").touch()
            hub = mock.MagicMock()
            hub.snapshot_download.return_value = tmp
            info = hub.HfApi.return_value.model_info.return_value
            info.sha = "0123abcd"
            with mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
                for tags in (["license:apache-2.0", "timm"], ["License:Apache-2.0"], ["license:mit", "license:mit"]):
                    info.tags = tags
                    self.assertIn(conv.download("a/b")[1], ("Apache-2.0", "MIT"), tags)
                    self.assertEqual(hub.snapshot_download.call_args.kwargs["revision"], "0123abcd")
                hub.snapshot_download.reset_mock()
                for tags in (
                    None,
                    ["timm"],
                    ["license:cc-by-nc-4.0"],
                    ["license:mit", "license:cc-by-nc-4.0"],
                    ["license:apache-2.0", "license:other"],
                ):
                    info.tags = tags
                    with self.assertRaisesRegex(ValueError, "licence"):
                        conv.download("a/b")
                info.tags, info.sha = ["license:mit"], None
                with self.assertRaisesRegex(ValueError, "revision"):
                    conv.download("a/b")
                hub.snapshot_download.assert_not_called()

    def test_a_pytorch_file_must_hold_a_dictionary(self):
        torch = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"torch": torch}):
            torch.load.return_value = {"model": {"a": 1}}
            self.assertEqual(conv.read_checkpoint(Path("x.pth")), {"a": 1})
            torch.load.return_value = [1, 2]
            with self.assertRaisesRegex(ValueError, "x.pth holds a list"):
                conv.read_checkpoint(Path("x.pth"))


if __name__ == "__main__":
    unittest.main()
