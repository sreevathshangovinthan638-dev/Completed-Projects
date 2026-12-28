import yaml

from .train import ROOT, train


def experiments():
    base = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    for seed in (42, 43, 44):
        for mode in [
            "clinical",
            "image",
            "concat",
            "attention",
            "gate",
            "missing",
            "quality",
        ]:
            yield dict(base, budget="full", fusion=mode, seed=seed)
    for arch in ["efficientnet", "resnet", "vit"]:
        yield dict(base, arch=arch, fusion="image")
    for dataset, mode in [
        ("isic", "image"),
        ("isic", "quality"),
        ("mel", "image"),
        ("combined", "image"),
        ("external", "image"),
    ]:
        yield dict(base, dataset=dataset, fusion=mode)


if __name__ == "__main__":
    for cfg in experiments():
        train(cfg, True)
