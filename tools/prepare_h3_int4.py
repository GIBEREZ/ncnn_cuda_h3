# SPDX-License-Identifier: Apache-2.0
"""Assemble a separate MiniMax-H3 directory with official ncnn INT4 Gemm weights."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
from subprocess import run
import os


NETWORKS = ("transformer/fl2va/transformer-core", "text_encoder/text_encoder",
            "transformer/ref2va/transformer-core")


def prepare_resources(src, dst):
    # Only immutable resources are shared. No cached modulation banks or old graphs.
    resources = [Path("LICENSE"), Path("NOTICE"), Path("text_encoder/embedding.bin")]
    for folder in ("processor", "vision", "vae", "audio_vae",
                   "transformer/fl2va/fixed-build", "transformer/ref2va/fixed-build"):
        resources.extend(p.relative_to(src) for p in (src / folder).iterdir()
                         if p.is_file() and (not folder.endswith("fixed-build")
                                             or p.name.startswith("modulations.ncnn.")))
    for rel in resources:
        original, target = src / rel, dst / rel
        target.parent.mkdir(exist_ok=True, parents=True)
        if target.exists():
            if original.samefile(target) or (original.stat().st_size < 1024 * 1024
                                              and original.read_bytes() == target.read_bytes()):
                continue
            raise FileExistsError(target)
        if original.stat().st_size >= 1024 * 1024:
            os.link(original, target)
        else:
            copyfile(original, target)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("converter", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--threads", default=10, type=int)
    args = parser.parse_args()
    src, dst = args.source.resolve(), args.destination.resolve()
    converter = args.converter.resolve()
    if not src.is_dir() or not converter.is_file():
        parser.error("Provide the H3 source directory and compiled converter")
    if dst == src or src in dst.parents or dst in src.parents or src.drive != dst.drive:
        parser.error("Use separate directories on the same volume")
    dst.mkdir(parents=True, exist_ok=False)
    prepare_resources(src, dst)
    for name in NETWORKS:
        (dst / name).parent.mkdir(parents=True, exist_ok=True)
        run([converter, src / (name + ".ncnn"), dst / (name + ".ncnn"), str(args.threads)], check=True)


if __name__ == "__main__":
    main()
