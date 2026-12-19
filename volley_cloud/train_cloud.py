"""Training jobs for a cloud GPU (Google Colab / RunPod / Lambda) - not for Claude, not for the PC.

1) action classifier on the public Volleyball Dataset (Ibrahim et al. 2016, 55 matches):
   pose-sequence features -> spiking / blocking / setting / digging / other.
   Split by match video (official split) so the test score is honest. Our first CPU run of this
   recipe reached macro-F1 ~0.50 on held-out matches (rules alone: ~0.26).
2) ball detector: fine-tune YOLO on volleyball ball images (e.g. the 25k-image VolleyVision set),
   then use it alongside ball.py's trajectory linking.

Usage on the GPU box:
   pip install ultralytics scikit-learn
   python train_cloud.py ball --data volleyball_ball.yaml --epochs 50
   python train_cloud.py actions --features actions_features.npz
"""
import argparse, numpy as np


def train_ball(a):
    from ultralytics import YOLO
    m = YOLO(a.base)
    m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch)
    print("best weights:", m.trainer.best)


def train_actions(a):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import f1_score
    D = np.load(a.features, allow_pickle=True)
    X, y, g = D["X"], D["y"], D["video"]
    test = np.isin(g, [4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47])
    clf = HistGradientBoostingClassifier(max_depth=3, max_iter=300, min_samples_leaf=40, l2_regularization=3.0)
    cv = [f1_score(y[~test][va], clf.fit(X[~test][tr], y[~test][tr]).predict(X[~test][va]), average="macro")
          for tr, va in GroupKFold(5).split(X[~test], y[~test], g[~test])]
    clf.fit(X[~test], y[~test])
    print("CV (train matches):", np.round(np.mean(cv), 3), " held-out matches:",
          round(f1_score(y[test], clf.predict(X[test]), average="macro"), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("ball"); s.add_argument("--data", required=True); s.add_argument("--base", default="yolo11s.pt")
    s.add_argument("--epochs", type=int, default=50); s.add_argument("--imgsz", type=int, default=1280)
    s.add_argument("--batch", type=int, default=8); s.set_defaults(f=train_ball)
    s = sp.add_parser("actions"); s.add_argument("--features", required=True); s.set_defaults(f=train_actions)
    a = ap.parse_args(); a.f(a)
