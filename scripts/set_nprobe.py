"""Write a fixed nprobe into an IVF index file in place."""

import argparse

import faiss


def main() -> None:
    """Set the IVF nprobe on disk and skip a no-op rewrite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--nprobe", type=int, required=True)
    parser.add_argument("--dry_run", action="store_true",
                        help="print the persisted nprobe and exit")
    args = parser.parse_args()

    index = faiss.read_index(args.index)
    ivf = faiss.extract_index_ivf(index)
    print(f"current nprobe: {ivf.nprobe}")
    if args.dry_run:
        print("dry run, no rewrite")
        return
    if ivf.nprobe == args.nprobe:
        print("already frozen at target, no rewrite")
        return
    ivf.nprobe = args.nprobe
    faiss.write_index(index, args.index)
    print(f"froze nprobe -> {args.nprobe} in {args.index}")


if __name__ == "__main__":
    main()
