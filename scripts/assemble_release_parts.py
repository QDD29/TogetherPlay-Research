#!/usr/bin/env python3
"""在 GitHub Actions / 本机合并 TP01–TP04 分卷，并逐字节校验原始 ZIP。

分卷形式: TP01_01_of_09.zip 内包含 TogetherPlay_01_...zip.part001。
只使用 Python 标准库，逐段流式写入；绝不执行 ZIP 中的文件。
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

GROUPS = {
    "01": ("TogetherPlay_01_Raw_Steam_and_Provenance.zip", 9, 177249912,
           "842725f10019da6d70fa7cccb14ea1935b96626f3fe0a41ad469f2e2c3caa5ae"),
    "02": ("TogetherPlay_02_Dense_Friends_Dataset.zip", 7, 136579697,
           "8ff61197784c37cf64358bef604e302ae4bf174b414fcb310449b78d30cc6493"),
    "03": ("TogetherPlay_03_Backbone_Experiments.zip", 12, 241914327,
           "974989ef579c5b924532147bb3f119e9bddcdca72a6e74536de8c6a589de6ea8"),
    "04": ("TogetherPlay_04_Early_Joint_Prototype.zip", 6, 123571498,
           "22a08f71b0b3966a4b92b56bfdfdb7fb65c83244545330631ee3278e14082c43"),
}


def restore(parts_dir: Path, output_dir: Path, group: str) -> Path:
    name, count, wanted_size, wanted_sha = GROUPS[group]
    dest = output_dir / name
    temp = output_dir / (name + ".partial")
    digest = hashlib.sha256()
    total = 0

    if dest.exists():
        raise FileExistsError(f"拒绝覆盖已有输出: {dest}")
    try:
        with temp.open("xb") as writer:
            for n in range(1, count + 1):
                archive = parts_dir / f"TP{group}_{n:02d}_of_{count:02d}.zip"
                member_name = f"{name}.part{n:03d}"
                if not archive.is_file():
                    raise FileNotFoundError(f"缺少分卷: {archive}")
                with zipfile.ZipFile(archive) as z:
                    entries = z.infolist()
                    if len(entries) != 1 or entries[0].filename != member_name:
                        raise ValueError(f"分卷成员不符合预期: {archive}")
                    with z.open(entries[0]) as reader:
                        while True:
                            chunk = reader.read(1 << 20)
                            if not chunk:
                                break
                            writer.write(chunk)
                            digest.update(chunk)
                            total += len(chunk)
                print(f"  已校验分卷 {n}/{count}: {archive.name}", flush=True)

        actual_sha = digest.hexdigest()
        if total != wanted_size or actual_sha != wanted_sha:
            raise ValueError(
                f"{name}: 完整性校验失败 (bytes={total}, sha256={actual_sha})"
            )
        # 确认合并后是可读取的完整 ZIP，包括中央目录
        with zipfile.ZipFile(temp) as z:
            if z.testzip() is not None:
                raise ValueError(f"{name}: 内部 ZIP CRC 校验失败")
        temp.rename(dest)
        print(f"PASS {name} ({total} bytes, SHA256={actual_sha})", flush=True)
        return dest
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="重建并验证 TogetherPlay 分类压缩包 01—04")
    parser.add_argument("--parts-dir", type=Path, default=Path("parts"))
    parser.add_argument("--output-dir", type=Path, default=Path("restored"))
    parser.add_argument("--groups", default="01,02,03,04",
                        help="要恢复的类别，逗号分隔：01,02,03,04")
    args = parser.parse_args()
    groups = [s.strip() for s in args.groups.split(",") if s.strip()]
    if not groups or len(set(groups)) != len(groups) or any(g not in GROUPS for g in groups):
        parser.error("groups 必须是不重复的 01,02,03,04 子集")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for group in groups:
        restore(args.parts_dir, args.output_dir, group)
    print(f"成功恢复并校验 {len(groups)} 个原始 ZIP。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# 合并 ZIP 分卷并检查文件
