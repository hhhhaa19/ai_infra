# vla_infer（C++）用的输入/参考数据：把 vision_io.pt、prefix_io.pt、denoise_io.pt 里的样本转成裸 .bin，再把 C++ 的输出和参考比。
# 用法（在 Orin 仓库根目录，venv ~/venvs/ai_infra）：
#   python src/vla/dump_bins.py dump  [样本号，默认 0]   → data/vla/*.bin
#   python src/vla/dump_bins.py check [actions.bin 路径，默认 data/vla/actions.bin]（同目录有 img_emb_out.bin 就顺便查引擎 A）
# .bin 就是按行优先排好的裸数据，没有文件头；形状和类型写在下表里，C++ 那边按引擎的张量形状读：
#   pixels [3,3,512,512] f32，取值 [0,1]（3 路相机；torch.rand 随机图）| ref_img_emb [3,64,960] f32（PyTorch FP32 视觉输出）
#   img_emb [3,64,960] f32（= ref_img_emb，跳过 A 时用）| lang_tokens [48] i32 | lang_mask [48] f32 | state [32] f32
#   noise [50,32] f32 | t_emb [10,720] f32（10 步的时间编码表）| ref_actions [50,32] f32（PyTorch FP32 10 步后的动作）
import os, sys
import torch

SRC = "build-onnx/vla"
DST = "data/vla"


def dump(s):
    pio = torch.load(os.path.join(SRC, "prefix_io.pt"))
    dio = torch.load(os.path.join(SRC, "denoise_io.pt"))
    vio = torch.load(os.path.join(SRC, "vision_io.pt"))
    items = {
        "pixels": vio["pixels"][s].float(),
        "ref_img_emb": vio["img_emb"][s].float(),
        "img_emb": pio["img_emb"][s].float(),
        "lang_tokens": pio["lang_tokens"][s].to(torch.int32),
        "lang_mask": pio["lang_mask"][s].float(),
        "state": pio["state"][s].float(),
        "noise": dio["noise"][s][0].float(),
        "t_emb": dio["t_emb"][:, 0].float(),
        "ref_actions": dio["actions"][s][0].float(),
    }
    os.makedirs(DST, exist_ok=True)
    for name, t in items.items():
        path = os.path.join(DST, f"{name}.bin")
        t.contiguous().numpy().tofile(path)
        print(f"{path}: {tuple(t.shape)} {t.dtype}, {os.path.getsize(path)} bytes")


def check(path):
    emb_path = os.path.join(os.path.dirname(path), "img_emb_out.bin")
    if os.path.exists(emb_path):
        n = 3 * 64 * 960
        e = torch.from_file(emb_path, size=n, dtype=torch.float32)
        r = torch.from_file(os.path.join(DST, "ref_img_emb.bin"), size=n, dtype=torch.float32)
        d = e - r
        print(f"img_emb (engine A) vs PyTorch FP32: max_abs {d.abs().max():.2e}  "
              f"rel_l2 {(d.norm() / r.norm()).item():.2e}  finite {torch.isfinite(e).all().item()}")
    out = torch.from_file(path, size=50 * 32, dtype=torch.float32).reshape(50, 32)
    ref = torch.from_file(os.path.join(DST, "ref_actions.bin"), size=50 * 32, dtype=torch.float32).reshape(50, 32)
    d = out - ref
    print(f"actions vs PyTorch FP32: max_abs {d.abs().max():.2e}  rel_l2 {(d.norm() / ref.norm()).item():.2e}  "
          f"real-6-dims max_abs {d[:, :6].abs().max():.2e}  finite {torch.isfinite(out).all().item()}")
    print("noise floor (native bf16 vs FP32): rel_l2 6.2e-3 / 9.6e-3 for samples 0 / 1")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dump"
    if cmd == "dump":
        dump(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    else:
        check(sys.argv[2] if len(sys.argv) > 2 else os.path.join(DST, "actions.bin"))
