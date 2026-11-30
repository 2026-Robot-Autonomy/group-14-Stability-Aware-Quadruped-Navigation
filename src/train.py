"""Training entry point.

Usage:
    python src/train.py --config configs/train_config.yaml
"""
import argparse
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(f"Running experiment: {cfg['experiment_name']}")

    # TODO 1: create the environment (src/envs/quadruped_env.py)
    # TODO 2: create the agent (src/agents/)
    # TODO 3: training loop — log rewards, save checkpoints to cfg['logging']['save_dir']
    # TODO 4: save training curve to results/plots/


if __name__ == "__main__":
    main()
