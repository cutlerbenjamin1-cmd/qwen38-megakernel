"""Orientation and layout check against Hugging Face transformers' own Qwen3.5 code: its vision tower
(Qwen3_5VisionModel, fp32, the mmproj's weights) and image processor (Qwen2VLImageProcessorPil) on vit_check's dumps
(<prefix>.<i>.img.f32 / .img2.f32 / .vit.f32 / .mtmd.f32 + .txt), and its text model's M-RoPE positions
(Qwen3_5Model.get_rope_index) against the engine's rule (engine.cu rope_sync). The rows of the tower on vit_cpu's own
pixels match to the merger's GELU (tanh in llama.cpp and here, exact erf in the checkpoint), while its mirrored,
flipped, transposed or (frame pairs) frame-swapped input is far off: an orientation bug would make one of those the
closest. Needs numpy, torch, transformers with qwen3_5, Pillow and gguf-py (LLAMA=<llama.cpp checkout>).
Usage: python hf_ref.py <mmproj.gguf> <dump prefix> img <i>=<image file> ...   (vit_check --dump prefix images)
       python hf_ref.py <mmproj.gguf> <dump prefix> pair <i> ...                (vit_check --pair --dump prefix)"""
import os
import sys
import types

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.environ.get("LLAMA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "llama.cpp")), "gguf-py"))
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model, Qwen3_5TextRotaryEmbedding, Qwen3_5VisionModel  # noqa: E402


def check_positions():
    """a prompt of text, an image (3 x 4 tokens), text and a video of 3 frame pairs (2 x 5) with time texts between:
    get_rope_index's (t, h, w) per token == the engine's; and its frequency-to-axis map == the engine's pos3[i % 3]"""
    segs = [("t", 5), ("img", (6, 8)), ("t", 3), ("vid", (6, 4, 10)), ("t", 2), ("vid", None), ("t", 2), ("vid", None), ("t", 2)]
    kinds, img_thw, vid_thw = [], [], []
    for kind, x in segs:
        if kind == "t":
            kinds += [0] * x
        elif kind == "img":
            kinds += [1] * (x[0] // 2 * x[1] // 2)
            img_thw.append([1, x[0], x[1]])
        else:
            if x is not None:
                vid_thw.append([x[0] // 2, x[1], x[2]])
            kinds += [2] * (vid_thw[-1][1] // 2 * vid_thw[-1][2] // 2)
    fake = types.SimpleNamespace(config=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2)))
    fake.get_vision_position_ids = Qwen3_5Model.get_vision_position_ids.__get__(fake)
    pos, _ = Qwen3_5Model.get_rope_index(fake, torch.zeros(1, len(kinds), dtype=torch.long), torch.tensor([kinds]),
                                         torch.tensor(img_thw), torch.tensor(vid_thw))
    eng, p, shift = [], 0, 0  # (engine.cu rope_sync: a span's row q at rope base r: (r, r + q / nx, r + q % nx))
    for kind, x in segs:
        if kind == "t":
            eng += [[p + k - shift] * 3 for k in range(x)]
            p += x
            continue
        h, w = (x[0], x[1]) if kind == "img" else (vid_thw[0][1], vid_thw[0][2])
        ny, nx, r = h // 2, w // 2, p - shift
        eng += [[r, r + q // nx, r + q % nx] for q in range(nx * ny)]
        p += nx * ny
        shift += nx * ny - max(nx, ny)
    rot = object.__new__(Qwen3_5TextRotaryEmbedding)
    rot.mrope_section = [11, 11, 10]
    axis = rot.recomposition_frequencies(torch.arange(3).float().view(3, 1, 1, 1).expand(3, 1, 1, 32).clone())[0, 0, :32]
    ok = pos[:, 0].T.tolist() == eng and axis.long().tolist() == [i % 3 for i in range(32)]
    print(f"text M-RoPE positions ({len(kinds)} tokens) and frequency axes: {'the same as the engine' if ok else 'DIFFER'}")
    return ok


mm = gguf.GGUFReader(sys.argv[1])
T = {t.name: t for t in mm.tensors}


def check_tower(shape, defaults=None):
    """the mmproj's clip.vision.* keys against the tower this script's config hard-codes (Qwen3.8-27B's; vit_cpu reads
    them from the file): another tower would be compared with the wrong model"""
    for k, want in shape.items():
        f = mm.fields.get("clip.vision." + k)
        got = f.contents() if f is not None else (defaults or {}).get(k)
        if got is None or abs(got - want) > 1e-6 * abs(want):
            sys.exit(f"{sys.argv[1]}: clip.vision.{k} is {got}, this script's config has {want} (Qwen3.8-27B's tower)")


check_tower({"block_count": 27, "embedding_length": 1152, "feed_forward_length": 4304, "attention.head_count": 16,
             "projection_dim": 5120, "attention.layer_norm_epsilon": 1e-6}, {"attention.layer_norm_epsilon": 1e-6})
if int(np.prod(T["v.position_embd.weight"].shape)) != 2304 * 1152:
    sys.exit(f"{sys.argv[1]}: the position embedding is not 2304 x 1152 (this script's config)")


def W(name):
    t = T[name]
    return torch.from_numpy(dequantize(t.data, t.tensor_type).astype(np.float32).reshape([int(x) for x in reversed(t.shape)]).copy())


cfg = Qwen3_5VisionConfig(depth=27, hidden_size=1152, hidden_act="gelu_pytorch_tanh", intermediate_size=4304, num_heads=16,
                          in_channels=3, patch_size=16, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=5120,
                          num_position_embeddings=2304, rope_parameters={"rope_type": "axial", "rope_theta": 10000.0})
cfg._attn_implementation = "eager"
model = Qwen3_5VisionModel(cfg).eval()
# the converter's names (llama.cpp conversion/qwen3vl.py): the Conv3d's two temporal slices are .weight / .weight.1
sd = {"patch_embed.proj.weight": torch.stack([W("v.patch_embd.weight"), W("v.patch_embd.weight.1")], 2),
      "patch_embed.proj.bias": W("v.patch_embd.bias"), "pos_embed.weight": W("v.position_embd.weight"),
      "merger.norm.weight": W("v.post_ln.weight"), "merger.norm.bias": W("v.post_ln.bias"),
      "merger.linear_fc1.weight": W("mm.0.weight"), "merger.linear_fc1.bias": W("mm.0.bias"),
      "merger.linear_fc2.weight": W("mm.2.weight"), "merger.linear_fc2.bias": W("mm.2.bias")}
for l in range(cfg.depth):
    for a, b in (("ln1", "norm1"), ("ln2", "norm2"), ("attn_qkv", "attn.qkv"), ("attn_out", "attn.proj"),
                 ("ffn_up", "mlp.linear_fc1"), ("ffn_down", "mlp.linear_fc2")):
        for s in ("weight", "bias"):
            sd[f"blocks.{l}.{b}.{s}"] = W(f"v.blk.{l}.{a}.{s}")
missing, unexpected = model.load_state_dict(sd, strict=False)
assert not [k for k in missing if "inv_freq" not in k] and not unexpected, (missing, unexpected)
proc = Qwen2VLImageProcessorPil(patch_size=16, merge_size=2, temporal_patch_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3,
                                size={"shortest_edge": 8 * 1024, "longest_edge": 4096 * 1024})  # (llama.cpp's limits)


def patchify(frames, th, tw):
    """HWC frames (1: an image, its copy as the second; 2: a pair) -> the processor's flat patches (gh * gw, C * 2 * 16
    * 16), ordered (gh / 2, gw / 2, 2, 2) and within a patch (C, T, 16, 16)"""
    if len(frames) == 1:
        frames = frames * 2
    a = np.stack([f.reshape(th, tw, 3).transpose(2, 0, 1) for f in frames], 1)  # C, T, H, W
    gh, gw = th // 16, tw // 16
    p = a.reshape(3, 2, gh // 2, 2, 16, gw // 2, 2, 16).transpose(2, 5, 3, 6, 0, 1, 4, 7)
    return torch.from_numpy(np.ascontiguousarray(p.reshape(gh * gw, 3 * 2 * 256)))


@torch.no_grad()
def tower(pix, th, tw):
    return model(pix, torch.tensor([[1, th // 16, tw // 16]])).pooler_output.double().numpy()


def rel(ref, got):  # mean row relative L2
    return (np.linalg.norm(got - ref, axis=1) / np.linalg.norm(ref, axis=1)).mean()


torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
ok = check_positions()
exact_gelu = model.merger.act_fn
prefix, mode = sys.argv[2], sys.argv[3]
for arg in sys.argv[4:]:
    i, _, path = arg.partition("=")
    p = f"{prefix}.{i}"
    tw, th, nt, ne = map(int, open(p + ".txt").read().split())
    vit = np.fromfile(p + ".vit.f32", np.float32).reshape(nt, ne).astype(np.float64)
    mtmd = np.fromfile(p + ".mtmd.f32", np.float32).reshape(nt, ne).astype(np.float64)
    frames = [np.fromfile(p + ".img.f32", np.float32)] + ([np.fromfile(p + ".img2.f32", np.float32)] if mode == "pair" else [])
    print(f"{mode} {i} {os.path.basename(path)}: {tw} x {th}, {nt} tokens", flush=True)
    if mode == "img" and path:
        b = proc(images=Image.open(path).convert("RGB"), return_tensors="np")
        g = b["image_grid_thw"][0]
        if (g[1] * 16, g[2] * 16) != (th, tw):
            print(f"   HF processor size {g[2] * 16} x {g[1] * 16}: another size")
        else:
            lv = np.abs(np.rint((b["pixel_values"] * 0.5 + 0.5) * 255) - np.rint((patchify(frames, th, tw).numpy() * 0.5 + 0.5) * 255))
            r = tower(torch.from_numpy(b["pixel_values"]), th, tw)
            print(f"   HF processor: the same size; u8 levels differing {np.count_nonzero(lv)} of {lv.size} (max {lv.max():.0f}); "
                  f"its rows vs vit_cpu {rel(r, vit):.3e}")
    base = tower(patchify(frames, th, tw), th, tw)
    model.merger.act_fn = torch.nn.GELU(approximate="tanh")
    tanh = tower(patchify(frames, th, tw), th, tw)
    model.merger.act_fn = exact_gelu
    print(f"   HF tower on vit_cpu's pixels vs vit_cpu {rel(base, vit):.3e} (its merger GELU in the tanh form: {rel(tanh, vit):.3e}), "
          f"vs libmtmd {rel(base, mtmd):.3e}")
    f3 = [f.reshape(th, tw, 3) for f in frames]
    ctl = {"mirrored": [f[:, ::-1] for f in f3], "flipped": [f[::-1] for f in f3]}
    if th == tw:
        ctl["transposed"] = [f.transpose(1, 0, 2) for f in f3]
    if mode == "pair":
        ctl["frames swapped"] = f3[::-1]
    worst = rel(tanh, vit)
    for name, fr in ctl.items():
        d = rel(tower(patchify([np.ascontiguousarray(f).reshape(-1) for f in fr], th, tw), th, tw), vit)
        print(f"   control: HF tower on the {name} input vs vit_cpu {d:.3e}")
        ok &= d > 10 * worst
sys.exit(0 if ok else 1)
