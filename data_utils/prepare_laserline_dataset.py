"""Prepare a train/test folder split for laser line scan classification."""

import argparse
import random
import shutil
from pathlib import Path


SUPPORTED_EXTENSIONS = {'.txt', '.csv', '.npy', '.xyz'}


def parse_args():
    parser = argparse.ArgumentParser('Prepare laser line dataset split')
    parser.add_argument('--input_root', type=str, required=True, help='Input root with class subfolders')
    parser.add_argument('--output_root', type=str, default='data/laserline_burr', help='Output split root')
    parser.add_argument('--test_ratio', type=float, default=0.2, help='ratio for test split')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--copy', action='store_true', default=False, help='copy files instead of symlink')
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    in_root = Path(args.input_root)
    out_root = Path(args.output_root)
    (out_root / 'train').mkdir(parents=True, exist_ok=True)
    (out_root / 'test').mkdir(parents=True, exist_ok=True)

    class_dirs = sorted([d for d in in_root.iterdir() if d.is_dir()])
    if len(class_dirs) < 2:
        raise ValueError('Need at least two class subfolders in input_root (e.g., IO and NIO).')

    for cls_dir in class_dirs:
        files = [f for f in sorted(cls_dir.iterdir()) if f.suffix.lower() in SUPPORTED_EXTENSIONS and f.is_file()]
        random.shuffle(files)
        split_idx = max(1, int(len(files) * (1.0 - args.test_ratio)))
        train_files = files[:split_idx]
        test_files = files[split_idx:] if split_idx < len(files) else files[-1:]

        for split_name, split_files in [('train', train_files), ('test', test_files)]:
            target_dir = out_root / split_name / cls_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)
            for src in split_files:
                dst = target_dir / src.name
                if dst.exists():
                    dst.unlink()
                if args.copy:
                    shutil.copy2(src, dst)
                else:
                    dst.symlink_to(src.resolve())

        print(f'{cls_dir.name}: train={len(train_files)}, test={len(test_files)}')

    print(f'Dataset prepared at {out_root}')


if __name__ == '__main__':
    main()
