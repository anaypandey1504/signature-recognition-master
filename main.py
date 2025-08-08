# main.py

import argparse
from sigrecog import run as run_basic
from sigrecogtf import run as run_tf

def main():
    parser = argparse.ArgumentParser(description="Signature Recognition System")
    parser.add_argument('--backend', type=str, default='basic', choices=['basic', 'tensorflow'],
                        help="Choose backend: 'basic' for classical, 'tensorflow' for TF-based")
    parser.add_argument('--mode', type=str, default='test', choices=['train', 'test'],
                        help="Mode: 'train' or 'test'")
    parser.add_argument('--data-dir', type=str, default='data/test',
                        help="Path to the dataset directory (expects subfolder with author ID like '021')")
    args = parser.parse_args()

    print(f"Running Signature Recognition using {args.backend} backend in {args.mode} mode...")

    if args.backend == 'basic':
        run_basic(mode=args.mode, data_dir=args.data_dir)
    else:
        run_tf(mode=args.mode, data_dir=args.data_dir)

if __name__ == "__main__":
    main()
