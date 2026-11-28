import argparse

from research import experiment_ccl, test, train


def progress(done, total, name):
    print(f"{done}/{total} | {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Kalibrasi dan evaluasi Tree Ring Detector.")
    parser.add_argument("phase", choices=("train", "test", "all", "ccl"), nargs="?", default="all")
    phase = parser.parse_args().phase
    if phase == "ccl":
        folder, scores, _ = experiment_ccl(progress=progress)
        print(folder, scores, flush=True)
    if phase in ("train", "all"):
        folder, model, scores = train(progress=progress)
        print(folder, model["winning_configuration"], model["parameters"], scores, flush=True)
    if phase in ("test", "all"):
        folder, scores, _ = test(progress=progress)
        print(folder, scores, flush=True)


if __name__ == "__main__":
    main()
