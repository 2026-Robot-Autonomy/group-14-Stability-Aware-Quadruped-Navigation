"""Run every experiment in sequence (after training): python -m experiments.run_all"""
from experiments import (demonstration_learning, disturbance_rejection, final_challenge, generalization,
                         locomotion_comparison, terrain_navigation)
import sys


def main():
    for mod in (locomotion_comparison, terrain_navigation, disturbance_rejection, demonstration_learning,
                generalization, final_challenge):
        print(f"\n===== {mod.__name__} =====")
        argv = sys.argv
        sys.argv = [mod.__name__]
        try:
            mod.main()
        finally:
            sys.argv = argv


if __name__ == "__main__":
    main()
