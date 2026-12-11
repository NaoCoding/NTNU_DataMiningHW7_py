"""Run HW7 with Python, numpy, scikit-learn and matplotlib."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import load_wine, make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
EPS_VALUES = (0.10, 0.15, 0.20, 0.25, 0.30)
K_VALUES = (2, 3, 4, 5, 6)


def kmeans(k):
    return KMeans(n_clusters=k, random_state=SEED, n_init=10)


def summarize(features, labels):
    assigned = labels != -1
    groups = len(np.unique(labels[assigned]))
    count = int(assigned.sum())
    score = silhouette_score(features[assigned], labels[assigned]) if 2 <= groups < count else None
    return groups, len(labels) - count, score


def score_text(score):
    return "N/A" if score is None else f"{score:.3f}"


def scatter(ax, features, labels, title):
    palette = ("#176f83", "#c45529", "#6558a5", "#598339", "#9d4374", "#986b1f")
    for index, label in enumerate(np.unique(labels[labels != -1])):
        group = features[labels == label]
        ax.scatter(*group.T, s=8, color=palette[index % len(palette)], alpha=0.8, linewidths=0)
    noise = features[labels == -1]
    if len(noise):
        ax.scatter(*noise.T, s=13, marker="x", color="#444444", linewidths=0.7)
    ax.set(title=title, xlabel="Feature 1", ylabel="Feature 2", aspect="equal")
    ax.grid(alpha=0.15)


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    print(f"scikit-learn {sklearn.__version__}")
    blobs, _ = make_blobs(n_samples=500, centers=3, cluster_std=0.65, random_state=SEED)
    moons, _ = make_moons(n_samples=500, noise=0.08, random_state=SEED)
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.6), layout="constrained")
    for row, (name, features, k, eps) in enumerate((("A", blobs, 3, 0.60), ("B", moons, 2, 0.20))):
        models = {
            "KMeans": kmeans(k),
            "Agglomerative (Ward)": AgglomerativeClustering(n_clusters=k, linkage="ward"),
            "DBSCAN": DBSCAN(eps=eps, min_samples=5),
        }
        predictions = []
        for ax, (method, model) in zip(axes[row], models.items()):
            labels = model.fit_predict(features)
            predictions.append(labels)
            groups, noise, score = summarize(features, labels)
            print(name, method, groups, noise, score_text(score), np.unique(labels, return_counts=True)[1])
            scatter(ax, features, labels, f"{name} | {method}\nSilhouette = {score_text(score)}")
        if name == "A":
            kept = predictions[2] != -1
            print("A partition agreement (ARI)", adjusted_rand_score(*predictions[:2]),
                  adjusted_rand_score(predictions[0][kept], predictions[2][kept]))
    fig.savefig(output / "synthetic.png", dpi=190)
    plt.close(fig)

    wine = load_wine()
    raw = wine.data
    scaled = StandardScaler().fit_transform(raw)
    raw_labels = kmeans(3).fit_predict(raw)
    labels_by_k = {k: kmeans(k).fit_predict(scaled) for k in K_VALUES}
    scores = {k: silhouette_score(scaled, labels) for k, labels in labels_by_k.items()}
    selected_k = max(scores, key=scores.get)
    print("Wine", raw.shape, "selected K without labels:", selected_k)
    for name, minimum, maximum in zip(wine.feature_names, raw.min(axis=0), raw.max(axis=0)):
        print(name, minimum, maximum)

    print("Wine class counts", np.bincount(wine.target))
    print("Raw", score_text(silhouette_score(raw, raw_labels)),
          score_text(normalized_mutual_info_score(wine.target, raw_labels)))
    print("Scaling partition agreement (ARI)", adjusted_rand_score(raw_labels, labels_by_k[3]))
    for k, labels in labels_by_k.items():
        print("K", k, score_text(scores[k]), score_text(normalized_mutual_info_score(wine.target, labels)),
              np.bincount(labels))
    fig, ax = plt.subplots(figsize=(7.0, 3.2), layout="constrained")
    ax.plot(K_VALUES, list(scores.values()), "o-", color="#176f83")
    for k, score in scores.items():
        ax.annotate(f"{score:.3f}", (k, score), xytext=(0, 8), textcoords="offset points", ha="center")
    ax.set(xlabel="Number of clusters (K)", ylabel="Silhouette", xticks=K_VALUES)
    ax.margins(x=0.10, y=0.25)
    ax.grid(alpha=0.2)
    fig.savefig(output / "wine-k.png", dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.1), sharex=True, sharey=True, layout="constrained")
    for ax, eps in zip(axes.flat, EPS_VALUES):
        labels = DBSCAN(eps=eps, min_samples=5).fit_predict(moons)
        groups, noise, score = summarize(moons, labels)
        print("eps", eps, groups, noise, score_text(score), np.unique(labels, return_counts=True)[1])
        scatter(ax, moons, labels, f"eps = {eps:.2f} | {groups} clusters, {noise} noise")
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.5, 0.5, "×  Noise (label −1)", transform=axes.flat[-1].transAxes, ha="center")
    fig.savefig(output / "moons-eps.png", dpi=190)
    plt.close(fig)

    for k in (2, 3):
        labels = kmeans(k).fit_predict(blobs)
        print("Practice KMeans A", k, summarize(blobs, labels), np.bincount(labels))
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(blobs)
        print("Practice Ward A", k, summarize(blobs, labels), np.bincount(labels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "figures")
    with threadpool_limits(limits=1):
        main(parser.parse_args().output)
