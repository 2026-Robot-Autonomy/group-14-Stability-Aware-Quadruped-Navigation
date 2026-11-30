"""Evaluate a trained policy and optionally render / record a video.

Usage:
    python src/evaluate.py --checkpoint models/<name> --render
    python src/evaluate.py --checkpoint models/<name> --record media/videos/trained.mp4
"""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--record", default=None, help="path to save an mp4 video")
    args = parser.parse_args()

    # TODO 1: load environment and trained policy from args.checkpoint
    # TODO 2: run args.episodes episodes, print average return / velocity
    # TODO 3: if args.record, save frames to an mp4 in media/videos/


if __name__ == "__main__":
    main()
