import os
import re
import matplotlib.pyplot as plt
from matplotlib.pyplot import MultipleLocator
import argparse


def parse_file(file):
    with open(file, 'r') as f:
        lines = [line.strip() for line in f.readlines()]

    data = []
    pattern = r"Average elasped time: \((.*?)\) second, performance: \((.*?)\) GFLOPS\. size: \((.*?)\)\."
    for line in lines:
        r = re.match(pattern, line)
        if r:
            gflops = float(r.group(2))
            data.append(gflops)
    return data


def plot(num1, num2, y1, y2, save_dir):
    x = [(i + 1) * 256 for i in range(len(y1))]
    fig = plt.figure(figsize=(12, 10))

    # rename 0 → cublas
    if num1 == 0:
        num1_label = "cublas"
    else:
        num1_label = f"{num1}"

    if num2 == 0:
        num2_label = "cublas"
    else:
        num2_label = f"{num2}"

    # line plots
    plt.plot(x, y1, c='k', linewidth=2, label=f"kernel_{num1_label}")
    plt.plot(x, y2, c='b', linewidth=2, label=f"kernel_{num2_label}")
    plt.legend()

    # FIX: scatter facecolors='none' (no fill)
    plt.scatter(x, y1, marker="s", s=60, facecolors='none', edgecolors='k', linewidth=2)
    plt.scatter(x, y2, marker="^", s=60, facecolors='none', edgecolors='b', linewidth=2)

    plt.tick_params(labelsize=10)
    plt.xlabel("Matrix size (M=N=K)", fontsize=12, fontweight='bold')
    plt.ylabel("Performance (GFLOPS)", fontsize=12, fontweight='bold')

    plt.title(f"Comparison between: kernel_{num1_label} and kernel_{num2_label}",
              fontsize=16, fontweight='bold')

    x_major_locator = MultipleLocator(256)
    plt.gca().xaxis.set_major_locator(x_major_locator)

    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/kernel_{num1_label}_vs_{num2_label}.png")
    plt.close()


def main(args):
    root = os.path.dirname(os.path.abspath(__file__))
    data1 = parse_file(os.path.join(root, f'test/test_kernel_{args.one}.txt'))
    data2 = parse_file(os.path.join(root, f'test/test_kernel_{args.another}.txt'))
    plot(args.one, args.another, data1, data2, args.save_dir)


def parse_args():
    parser = argparse.ArgumentParser(description='plot kernel performance')
    parser.add_argument('one', type=int, help='one kernel num')
    parser.add_argument('another', type=int, help='another kernel num')
    parser.add_argument('--save_dir', default='images')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
