#!/usr/bin/env python3
"""
Metaplot of motif density around an anchored BED coordinate
OR motif presence enrichment test
OR CDF of distance to closest motif from anchor (using seaborn ECDF).

Anchor logic:
- Anchor can be BED start or stop (--anchor start|stop)
- After strand correction, sequence is always oriented 5'->3'
- seq[up] is the anchor base
"""

import argparse
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pybedtools
from pyfaidx import Fasta
from scipy.stats import fisher_exact


# ----------------------------
# Sequence helpers
# ----------------------------

def rc(seq: str) -> str:
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def count_motif(seq: str, motifs) -> int:
    seq = seq.upper()
    motifs = [m.upper() for m in motifs]
    count = 0
    for m in motifs:
        idx = seq.find(m)
        while idx != -1:
            count += 1
            idx = seq.find(m, idx + 1)
    return count


def contains_any_motif(seq: str, motifs) -> bool:
    seq = seq.upper()
    return any(m.upper() in seq for m in motifs)


def motif_hit_positions(seq: str, motifs):
    seq = seq.upper()
    motifs = [m.upper() for m in motifs]
    hits = []
    for m in motifs:
        idx = seq.find(m)
        while idx != -1:
            hits.append(idx)
            idx = seq.find(m, idx + 1)
    return hits


def closest_motif_distance(seq: str, motifs, anchor_idx: int, absolute=True):
    hits = motif_hit_positions(seq, motifs)
    if not hits:
        return None

    if absolute:
        return min(abs(h - anchor_idx) for h in hits)

    # signed
    best = None
    for h in hits:
        d = h - anchor_idx
        key = (abs(d), d)
        if best is None or key < best[0]:
            best = (key, d)
    return best[1]


# ----------------------------
# Genomic helpers
# ----------------------------

def get_anchor_window(start, end, strand, up, down, anchor):
    if anchor == "start":
        if strand == '+':
            return start - up, start + down
        else:
            return end + up, end - down

    elif anchor == "stop":
        if strand == '+':
            return end - up, end + down
        else:
            return start + up, start - down

    else:
        raise ValueError("anchor must be 'start' or 'stop'")


def fetch_oriented_window_seq(fasta, chrom, start, end, strand, up, down, anchor):
    rstart, rend = get_anchor_window(start, end, strand, up, down, anchor)

    chrom_len = len(fasta[chrom])
    if rstart >= chrom_len or rend <= 0:
        return None, False

    rstart = max(0, rstart)
    rend = min(chrom_len, rend)

    window = up + down

    if strand == '+':
        seq = fasta[chrom][rstart:rend].seq.upper()
    else:
        seq = fasta[chrom][rend:rstart].seq.upper()
        seq = rc(seq)

    if len(seq) < window:
        seq += "N" * (window - len(seq))

    return seq, True


# ----------------------------
# Presence-only logic
# ----------------------------

def count_presence(bedfile, fasta, up, down, motifs, anchor):
    bt = pybedtools.BedTool(bedfile)

    total = 0
    with_motif = 0

    for g in bt:
        chrom = g.chrom
        if chrom not in fasta:
            continue

        seq, ok = fetch_oriented_window_seq(
            fasta, chrom, int(g.start), int(g.end),
            g.strand if g.strand in ("+", "-") else "+",
            up, down, anchor
        )
        if not ok:
            continue

        total += 1
        if contains_any_motif(seq, motifs):
            with_motif += 1

    return total, with_motif


# ----------------------------
# Metaplot logic
# ----------------------------

def process_bed_metaplot(bedfile, fasta, binsize, up, down, motifs, anchor):
    bt = pybedtools.BedTool(bedfile)

    window = up + down
    num_bins = window // binsize
    profiles = []

    for g in bt:
        chrom = g.chrom
        if chrom not in fasta:
            continue

        seq, ok = fetch_oriented_window_seq(
            fasta, chrom, int(g.start), int(g.end),
            g.strand if g.strand in ("+", "-") else "+",
            up, down, anchor
        )
        if not ok:
            continue

        profile = []
        for i in range(num_bins):
            s = i * binsize
            e = s + binsize
            profile.append(count_motif(seq[s:e], motifs) / binsize)

        profiles.append(profile)

    profiles = np.array(profiles)
    if profiles.size == 0:
        raise RuntimeError(f"No valid regions in {bedfile}")

    return profiles.mean(axis=0), profiles.shape[0]


# ----------------------------
# Closest-distance CDF logic
# ----------------------------

def process_bed_closest_distance(bedfile, fasta, up, down, motifs, anchor, absolute=True):
    bt = pybedtools.BedTool(bedfile)
    anchor_idx = up

    distances = []
    total = 0
    with_motif = 0

    for g in bt:
        chrom = g.chrom
        if chrom not in fasta:
            continue

        seq, ok = fetch_oriented_window_seq(
            fasta, chrom, int(g.start), int(g.end),
            g.strand if g.strand in ("+", "-") else "+",
            up, down, anchor
        )
        if not ok:
            continue

        total += 1
        d = closest_motif_distance(seq, motifs, anchor_idx, absolute=absolute)
        if d is not None:
            with_motif += 1
            distances.append(d)

    return distances, total, with_motif


# ----------------------------
# CLI
# ----------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("-f", "--fasta", required=True)
    p.add_argument("-b", "--beds", action="append", required=True)
    p.add_argument("-l", "--labels", action="append", required=True)
    p.add_argument("-o", "--output", default="output")
    p.add_argument("--bin", type=int, default=25)
    p.add_argument("--up", type=int, default=3000)
    p.add_argument("--down", type=int, default=3000)
    p.add_argument("--anchor", choices=["start", "stop"], default="start")
    p.add_argument("--motif", action="append")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--presence-only", action="store_true")
    p.add_argument("--closest-distance-cdf", action="store_true")
    p.add_argument("--closest-distance-signed", action="store_true")
    p.add_argument("--plotType", default="png")
    p.add_argument('--yMin',type=int)
    p.add_argument('--yMax', type=int)
    p.add_argument('--xMin',type=int)
    p.add_argument('--xMax',type=int)
    p.add_argument('--xlog',action='store_true')
    return p.parse_args()


# ----------------------------
# Main
# ----------------------------

def main():
    args = parse_args()

    if len(args.beds) != len(args.labels):
        sys.exit("Number of beds and labels must match")

    motifs = args.motif if args.motif else ["AATAAA"]
    fasta = Fasta(args.fasta)

    # ------------------------
    # Closest-distance CDF mode
    # ------------------------
    if args.closest_distance_cdf:
        absolute = not args.closest_distance_signed
        from matplotlib import pyplot as plt
        plt.figure(figsize=(3, 3))
        distList=[]
        for bed, label in zip(args.beds, args.labels):
            distances, total, with_motif = process_bed_closest_distance(
                bed, fasta, args.up, args.down,
                motifs, args.anchor,
                absolute=absolute
            )

            if len(distances) > 0:
                sns.ecdfplot(
                    x=distances,
                    label=f"{label}",
                    linewidth=2,
                    log_scale=args.xlog)

            print(
                f"[closest-distance-cdf] {label}: total={total}, "
                f"with_motif={with_motif}, without_motif={total-with_motif}",
                file=sys.stderr
            )
            if len(args.beds)==2: distList.append(distances)
        
        if len(args.beds)==2: 
            print(f"median of {args.labels[0]}: {np.median(distList[0])}")
            print(f"median of {args.labels[1]}: {np.median(distList[1])}")
            print(f"mean of {args.labels[0]}: {np.mean(distList[0])}")
            print(f"mean of {args.labels[1]}: {np.mean(distList[1])}")
                
        if absolute:
            if args.xMin is not None: xMin=args.xMin 
            else: xMin =0
            if args.xMax is not None: xMax=args.xMax
            else: xMax=args.up +args.down
            plt.xlabel("Distance to closest PAS (bp)")
            plt.xlim(xMin, xMax)
        else:
            plt.xlabel("Distance to closest motif (bp, signed)")
            plt.xlim(-args.up, args.down)

        plt.ylabel("Proportion")
        plt.ylim(0, 1)
        plt.legend(frameon=False)
        plt.tight_layout()

        out_plot = args.output + ".closest_distance_cdf." + args.plotType
        plt.savefig(out_plot, dpi=args.dpi)
        print(f"[closest-distance-cdf] wrote {out_plot}", file=sys.stderr)
        return

    # ------------------------
    # Metaplot mode (default)
    # ------------------------
    window = args.up + args.down
    if window % args.bin != 0:
        sys.exit("up + down must be divisible by bin size")

    x = np.arange(-args.up, args.down, args.bin)
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, FuncFormatter

    # --- deepTools-like styling ---
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "font.size": 16,
        "axes.labelsize": 16,
        "legend.fontsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize":16,
        "axes.linewidth": 1.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
    })

    cm = 1 / 2.54
    fig, ax = plt.subplots(figsize=(5, 5))

    for bed, label in zip(args.beds, args.labels):
        profile, n = process_bed_metaplot(
            bed, fasta, args.bin, args.up, args.down, motifs, args.anchor
        )
        ax.plot(x, profile, label=label)  # <-- removed (n=...)

    # Anchor line
    ax.axvline(0, color="black", linestyle="--", linewidth=1)

    # Labels
    ax.set_xlabel("Distance from center (bp)")
    ax.set_ylabel("Motif density")

    # --- Scientific notation like 2E-4 ---
    def sci_formatter(y, pos):
        return f"{y:.0E}"  # 2E-04 style

    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(FuncFormatter(sci_formatter))

    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))

    # Clean spines (deepTools look)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    xmin = args.up*-1
    xmax = args.down

    ax.set_xlim(xmin, xmax)
    ax.set_xticks([xmin, xmax])
    # Legend
    #ax.legend(loc="best", handlelength=1.5)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0, 1),
        bbox_transform=ax.transAxes,
        frameon=False,
        fontsize=12
    )
    # Fixed margins (no tight_layout)
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.16, top=0.98)

    out_plot = args.output + "." + args.plotType
    plt.title("PAS motif density surrounding CS",fontsize=16)
    plt.tight_layout()
    fig.savefig(out_plot, dpi=args.dpi)
    plt.close(fig)


'''
    fig,ax=plt.subplots(figsize=(2.75, 2.75))
    for bed, label in zip(args.beds, args.labels):
        profile, n = process_bed_metaplot(
            bed, fasta, args.bin, args.up, args.down, motifs, args.anchor
        )
        plt.plot(x, profile, label=f"{label} (n={n})", linewidth=2)

    plt.axvline(0, color="black", linestyle="--")
    plt.xlabel("Distance from anchor (bp)")
    plt.ylabel("Motif density")
    plt.legend()
    plt.tight_layout()

    out_plot = args.output + "." + args.plotType
    plt.savefig(out_plot, dpi=args.dpi)
    print(f"[metaplot] wrote {out_plot}", file=sys.stderr)
'''

if __name__ == "__main__":
    main()