"""
Metaplot of motif density around TSS (upstream + downstream), fixed for repeated -b/-l flags.

Usage example:
python sequenceEnrichment_meta_fixed.py \
  -f ../totalRNA_lariatAccumulation_analysis/GRCh38.p14.genome.fa \
  -b segData/segmentation/2hr.barriers.1kbTSSdistance.bed \
  -b segData/nullBEDs/2hr.barriers.intrageicNull.1kbTSSfiltered.bed \
  -l Barriers -l Null --up 1000 --down 1000
"""

import argparse
import sys
import os
import warnings
from pyfaidx import Fasta
import pybedtools
import numpy as np
import matplotlib.pyplot as plt

def rc(seq):
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]

def count_motif(seq, motif="AATAAA"):
    seq = seq.upper()
    motif = motif.upper()
    count = 0
    idx = seq.find(motif)
    while idx != -1:
        count += 1
        idx = seq.find(motif, idx + 1)
    return count

def get_tss_window(chrom, start, end, strand, up, down):
    """
    Return coordinates for full TSS window.
    For + strand: [TSS - up, TSS + down]
    For - strand: [TSS - down, TSS + up] (we later rc to orient sense left->right)
    """
    if strand == "+":
        tss = start
        rstart = max(0, tss - up)
        rend = tss + down
    else:
        tss = end
        rstart = max(0, tss - down)
        rend = tss + up
    return rstart, rend

def process_bed(bedfile, fasta, binsize, up, down, motif="AATAAA"):
    bt = pybedtools.BedTool(bedfile)
    window = up + down
    if window % binsize != 0:
        raise ValueError(f"Window (up+down={window}) must be divisible by binsize ({binsize}).")
    num_bins = window // binsize
    profiles = []
    skipped = 0

    for g in bt:
        chrom = g.chrom
        start = int(g.start)
        end = int(g.end)
        strand = g.strand if g.strand in ("+", "-") else "+"

        if chrom not in fasta:
            warnings.warn(f"Chromosome {chrom} not found in FASTA; skipping gene {getattr(g,'name', '.')}")
            skipped += 1
            continue

        rstart, rend = get_tss_window(chrom, start, end, strand, up, down)
        # If coordinates out of bounds of chromosome, adjust and skip if necessary
        # pyfaidx will raise if slice outside chrom; ensure bounds:
        chrom_len = len(fasta[chrom])
        if rstart >= chrom_len or rend <= 0:
            warnings.warn(f"Window for gene {getattr(g,'name', '')} on {chrom} out of chrom bounds; skipping.")
            skipped += 1
            continue
        rstart = max(0, rstart)
        rend = min(chrom_len, rend)
        seq = fasta[chrom][rstart:rend].seq.upper()

        # For minus strand, reverse-complement the extracted window to orient sense L->R
        if strand == "-":
            seq = rc(seq)

        # If the extracted sequence is shorter than expected (near chrom ends), pad with N's
        expected_len = window
        if len(seq) < expected_len:
            seq = seq + ("N" * (expected_len - len(seq)))

        profile = []
        for i in range(num_bins):
            s = i * binsize
            e = s + binsize
            subseq = seq[s:e]
            c = count_motif(subseq, motif)
            profile.append(c / binsize)  # motifs per base
        profiles.append(profile)

    if len(profiles) == 0:
        raise RuntimeError(f"No valid genes processed in {bedfile} (skipped {skipped}).")
    return np.array(profiles).mean(axis=0), len(profiles)

def parse_args():
    parser = argparse.ArgumentParser(description="Metaplot motif density around TSS. Accepts repeated -b and -l flags.")
    parser.add_argument("-f", "--fasta", required=True, help="Genome FASTA (pyfaidx indexed)")
    parser.add_argument("-b", "--beds", action="append", required=True,
                        help="BED file. Repeat -b for multiple files: -b file1 -b file2 ...")
    parser.add_argument("-l", "--labels", action="append", required=True,
                        help="Label for each BED file. Repeat -l for each -b in same order.")
    parser.add_argument("-o", "--output", default="metaplot.png")
    parser.add_argument("--bin", type=int, default=25, help="Bin size in bp")
    parser.add_argument("--up", type=int, default=3000, help="Upstream bp from TSS")
    parser.add_argument("--down", type=int, default=3000, help="Downstream bp from TSS")
    parser.add_argument("--motif", default="AATAAA", help="Motif to search (default AATAAA)")
    parser.add_argument("--dpi", type=int, default=300, help="Output figure DPI")
    return parser.parse_args()

def main():
    args = parse_args()

    # Flattened lists are already strings (action='append' gives list of strings)
    beds = args.beds
    labels = args.labels

    if len(beds) != len(labels):
        sys.exit(f"Error: number of -b/--beds ({len(beds)}) does not match number of -l/--labels ({len(labels)}).")

    window = args.up + args.down
    if window % args.bin != 0:
        sys.exit(f"Error: up+down ({window}) must be divisible by --bin ({args.bin}).")

    # load fasta
    if not os.path.exists(args.fasta):
        sys.exit(f"FASTA not found: {args.fasta}")
    fasta = Fasta(args.fasta)

    num_bins = window // args.bin
    x = np.arange(-args.up, args.down, args.bin)

    plt.figure(figsize=(8, 5))

    for bed, label in zip(beds, labels):
        print(f"Processing {bed} -> label '{label}'", file=sys.stderr)
        avg_profile, n_genes = process_bed(bed, fasta, args.bin, args.up, args.down, args.motif)
        print(f"  -> averaged over {n_genes} genes", file=sys.stderr)
        plt.plot(x, avg_profile, label=f"{label} (n={n_genes})", linewidth=2)

    plt.axvline(0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Relative distance to center (bp)",fontsize=14)
   
    plt.ylabel("Predicted PAS density",fontsize=14)
    plt.title("Predicted PAS density surrounding barriers",fontsize=18)
    plt.legend()
    plt.tight_layout()
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.tight_layout()
    plt.savefig(args.output, dpi=args.dpi)
    print(f"Saved figure to {args.output}", file=sys.stderr)

if __name__ == "__main__":
    main()
