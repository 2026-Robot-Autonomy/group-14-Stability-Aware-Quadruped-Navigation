"""Helpers for plotting training curves into results/plots/."""
import matplotlib.pyplot as plt


def plot_rewards(rewards, save_path="results/plots/reward_curve.png", title="Episode Reward"):
    plt.figure(figsize=(7, 4))
    plt.plot(rewards)
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
