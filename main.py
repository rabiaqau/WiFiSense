"""
End-to-end runner for the WiFiSense fall-detection project.

Usage:
    python main.py --all                 # train both models, evaluate, build demo
    python main.py --model cnnlstm       # train + evaluate one model
    python main.py --demo                # build the animated demo (needs a trained model)

Steps performed by --all:
    1. Train the 1D-CNN baseline
    2. Train the CNN-LSTM (main model)
    3. Evaluate the CNN-LSTM (metrics + confusion matrix)
    4. Build the animated live demo GIF
"""
import argparse

from src.train import train_model
from src.evaluate import evaluate
from src.demo import make_demo


def run_all():
    print("=" * 60, "\n[1/4] Training 1D-CNN baseline\n", "=" * 60, sep="")
    train_model("cnn1d")

    print("=" * 60, "\n[2/4] Training CNN-LSTM (main model)\n", "=" * 60, sep="")
    model, history = train_model("cnnlstm")

    print("=" * 60, "\n[3/4] Evaluating CNN-LSTM\n", "=" * 60, sep="")
    evaluate("cnnlstm", history=history, model=model)

    print("=" * 60, "\n[4/4] Building live demo\n", "=" * 60, sep="")
    make_demo("cnnlstm")

    print("\nDone. Check the outputs/ folder for weights, figures, and the demo GIF.")


def main():
    ap = argparse.ArgumentParser(description="WiFiSense pipeline")
    ap.add_argument("--all", action="store_true", help="run the full pipeline")
    ap.add_argument("--model", choices=["cnn1d", "cnnlstm"], help="train + evaluate one model")
    ap.add_argument("--demo", action="store_true", help="build the animated demo")
    args = ap.parse_args()

    if args.all:
        run_all()
    elif args.model:
        model, history = train_model(args.model)
        evaluate(args.model, history=history, model=model)
    elif args.demo:
        make_demo("cnnlstm")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
