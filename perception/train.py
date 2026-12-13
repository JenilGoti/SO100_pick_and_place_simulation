"""Train the SO-100 instance-segmentation model (YOLO26-seg) on datasets/so100_yolo.

Run from the project folder (the one with generate_dataset.py):

    # 1) quick smoke run: ~2% of the training images, 5 epochs, checks everything works
    .venv/bin/python perception/train.py --smoke

    # 2) full run (resume later with --resume if it gets interrupted)
    .venv/bin/python perception/train.py
    .venv/bin/python perception/train.py --resume

    # options
    .venv/bin/python perception/train.py --model yolo26n-seg.pt --epochs 60 --batch 8

When training ends the best weights are evaluated on the held-out test split
(mask and box mAP per class) and, unless --no-export, exported to ONNX next to
best.pt. Results go to runs/seg/<name>/.
"""

import argparse
import json
import os
import sys
import time


def pick_device(requested):
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def subsample(data_yaml, train_every, val_every):
    """Write <data>_t<N>_v<M>.yaml whose train/val splits list every Nth/Mth frame
    of each episode and camera. The test split stays complete. Returns the yaml path."""
    import glob
    import yaml
    root = os.path.dirname(os.path.abspath(data_yaml))
    with open(data_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tag = f"t{train_every}_v{val_every}"
    for split, every in (("train", train_every), ("val", val_every)):
        if every <= 1:
            continue
        groups = {}
        for im in sorted(glob.glob(os.path.join(root, cfg[split], "*.png"))):
            ep, _, cam = os.path.basename(im)[:-4].split("_")
            groups.setdefault((ep, cam), []).append(im)
        keep = [im for ims in groups.values() for im in ims[::every]]
        list_path = os.path.join(root, f"{split}_{tag}.txt")
        with open(list_path, "w", encoding="utf-8") as f:
            f.write("\n".join(keep) + "\n")
        cfg[split] = os.path.basename(list_path)
        print(f"{split}: {len(keep)} of {sum(len(v) for v in groups.values())} images (every {every})")
    out = os.path.join(root, f"data_{tag}.yaml")
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="datasets/so100_yolo/data.yaml")
    p.add_argument("--model", default="yolo26s-seg.pt",
                   help="pretrained weights: yolo26n-seg.pt (smallest) or yolo26s-seg.pt (recommended)")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=16, help="lower it (8, 4) if you run out of memory")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="auto", help="auto, mps, cpu, or a CUDA index like 0")
    p.add_argument("--workers", type=int, default=4, help="dataloader processes")
    p.add_argument("--patience", type=int, default=20, help="stop after N epochs without improvement")
    p.add_argument("--fraction", type=float, default=1.0, help="share of training images to use")
    p.add_argument("--val-every", type=int, default=1,
                   help="use every Nth validation frame (validation runs after every epoch)")
    p.add_argument("--train-every", type=int, default=1,
                   help="use every Nth training frame per episode and camera (sim frames are "
                        "near-duplicates, so 2-4 loses little and trains 2-4x faster)")
    p.add_argument("--cache", choices=["none", "ram", "disk"], default="none",
                   help="cache decoded images; 'ram' is fastest if you have the memory")
    p.add_argument("--project", default="runs/seg")
    p.add_argument("--name", default=None, help="run folder name (default: so100_<model>)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="5 epochs on 2%% of the data, to check the setup")
    p.add_argument("--resume", action="store_true", help="continue the last interrupted run of --name")
    p.add_argument("--no-export", action="store_true", help="skip ONNX export at the end")
    args = p.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics is not installed. Run:  .venv/bin/pip install -U ultralytics")

    if not os.path.exists(args.data):
        sys.exit(f"{args.data} not found. Run perception/convert.py first.")

    test_data = args.data                      # final test always uses the full test split
    if (args.train_every > 1 or args.val_every > 1) and not args.resume:
        args.data = subsample(args.data, args.train_every, args.val_every)

    model_tag = os.path.splitext(os.path.basename(args.model))[0].replace("-seg", "")
    name = args.name or (f"so100_{model_tag}" + ("_smoke" if args.smoke else ""))
    # absolute, otherwise Ultralytics nests it under its own runs/segment/ folder
    args.project = os.path.abspath(args.project)
    run_dir = os.path.join(args.project, name)
    device = pick_device(args.device)

    if args.resume:
        last = os.path.join(run_dir, "weights", "last.pt")
        if not os.path.exists(last):
            sys.exit(f"nothing to resume: {last} does not exist")
        print(f"Resuming {last}")
        YOLO(last).train(resume=True)
    else:
        epochs, fraction = args.epochs, args.fraction
        if args.smoke:
            epochs, fraction = 5, min(fraction, 0.02)
        print(f"Training {args.model} on {args.data}: {epochs} epochs, batch {args.batch}, "
              f"device {device}, {fraction:.0%} of train images -> {run_dir}")
        model = YOLO(args.model)          # downloads the COCO-pretrained weights on first use
        start = time.time()
        model.train(
            data=args.data,
            epochs=epochs,
            imgsz=args.imgsz,             # 640x480 frames are letterboxed to 640
            batch=args.batch,
            device=device,
            workers=args.workers,
            cache=False if args.cache == "none" else args.cache,
            fraction=fraction,
            patience=args.patience,
            project=args.project,
            name=name,
            exist_ok=False,
            seed=args.seed,
            deterministic=False,
            optimizer="auto",
            cos_lr=True,
            close_mosaic=min(10, max(1, epochs // 5)),
            # augmentation: geometry and brightness yes, HUE NO (colour is read from
            # the mask pixels later, so the network must not learn red == orange)
            mosaic=1.0,
            copy_paste=0.3,
            fliplr=0.5,
            degrees=0.0,
            scale=0.3,
            translate=0.1,
            hsv_h=0.0,
            hsv_s=0.3,
            hsv_v=0.3,
            overlap_mask=True,
            mask_ratio=4,
            plots=True,
        )
        minutes = (time.time() - start) / 60
        print(f"Training took {minutes:.1f} min ({minutes / epochs:.1f} min per epoch)")
        run_dir = str(model.trainer.save_dir)

    best = os.path.join(run_dir, "weights", "best.pt")
    print(f"\nEvaluating {best} on the TEST split")
    model = YOLO(best)
    m = model.val(data=test_data, split="test", imgsz=args.imgsz, batch=args.batch,
                  device=device, project=os.path.abspath(run_dir), name="test_eval",
                  exist_ok=True, plots=True)
    names = model.names
    summary = {
        "weights": best,
        "mask_mAP50_95": float(m.seg.map), "mask_mAP50": float(m.seg.map50),
        "box_mAP50_95": float(m.box.map), "box_mAP50": float(m.box.map50),
        "mask_mAP50_95_per_class": {names[int(c)]: float(m.seg.maps[int(c)]) for c in m.seg.ap_class_index},
    }
    with open(os.path.join(run_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    if not args.no_export and not args.smoke:
        try:
            path = model.export(format="onnx", imgsz=args.imgsz)
            print(f"Exported {path}")
        except Exception as exc:  # export is a convenience; training results are already saved
            print(f"ONNX export skipped ({exc}). Install it with: .venv/bin/pip install onnx onnxslim")
    print(f"\nDone. Curves and sample predictions: {run_dir}/")


if __name__ == "__main__":
    main()
