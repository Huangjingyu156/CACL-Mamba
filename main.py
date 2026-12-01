"""Training and evaluation entry point for CACL-Mamba experiments."""

import os
os.environ['PYTHONHASHSEED'] = '42'
os.environ["SB_DISABLE_QUIRKS"] = "allow_tf32"

import argparse
import csv
from pathlib import Path
import torch
from tqdm import tqdm
from models.caclmamba import CACLMamba
from datasets import get_lmvd_dataloader
from models.contrastive_loss import contrastive_loss, cross_modal_contrastive_loss
from datetime import datetime
from project_config import load_config, project_path

import numpy as np
import random
def set_seed(seed=42):
    """
    Set the original experiment seed and deterministic backend settings.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True, warn_only=False)

MODEL_REGISTRY = {"caclmamba": CACLMamba}

def parse_args():
    config = load_config()

    parser = argparse.ArgumentParser(description="Train and test a model.")
    parser.add_argument("--dataset_root", type=str, help="LMVD root containing labels.csv")
    parser.add_argument("--save_dir", type=str)
    parser.add_argument(
        "-m",
        "--model_name",
        type=str,
        choices=["caclmamba"],
    )
    parser.add_argument("-e", "--epochs", type=int)
    parser.add_argument("-bs", "--batch_size", type=int)
    parser.add_argument("-lr", "--learning_rate", type=float)
    parser.add_argument("-lr_decay", "--scheduler", action="store_true")
    parser.add_argument("-ds", "--dataset", type=str, choices=["lmvd"])
    parser.add_argument("-g", "--gpu", type=str)
    parser.add_argument("-tqdm", "--tqdm_able", type=bool)
    parser.add_argument("-tr", "--train", action="store_true")
    parser.add_argument("-d", "--device", type=str, nargs="*")

    parser.add_argument("--cl_alpha", type=float, help="Global contrastive loss weight")
    parser.add_argument("--cl_temp", type=float, help="Global contrastive temperature")
    parser.add_argument("--test", action="store_true", help="Evaluate a supplied checkpoint without training")
    parser.add_argument("--load_model_path", type=str, default=None, help="Checkpoint path for evaluation or training warm start")

    parser.set_defaults(**config)
    args = parser.parse_args()

    if args.test and not args.load_model_path:
        parser.error("--test requires --load_model_path")
    if not args.train and not args.test:
        parser.error("Select --train or --test")
    if not args.device:
        parser.error("--device requires at least one device")

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    args.dataset_root = str(project_path(args.dataset_root))
    args.save_dir = str(project_path(args.save_dir))
    if args.load_model_path:
        args.load_model_path = str(project_path(args.load_model_path))

    return args


def train_epoch(
    net,
    train_loader,
    loss_fn,
    optimizer,
    device,
    current_epoch,
    total_epochs,
    tqdm_able,
    args,
):
    """
    Train the model for one epoch.
    """
    net.train()
    sample_count = 0
    running_loss = 0.0
    correct_count = 0
    running_cl_loss = 0.0

    with tqdm(
        train_loader,
        desc=f"Training epoch {current_epoch}/{total_epochs}",
        leave=False,
        unit="batch",
        disable=tqdm_able,
    ) as pbar:
        for x, y, mask in pbar:
            x, y, mask = x.to(device), y.to(device).unsqueeze(1), mask.to(device)

            optimizer.zero_grad()


            y_pred, feat_pooled, xa_pooled, xv_pooled = net(x, mask)


            main_loss = loss_fn(y_pred, y.to(torch.float32))


            cl_loss = contrastive_loss(feat_pooled, y.squeeze(), temp=args.cl_temp)


            if xa_pooled is not None and xv_pooled is not None:
                cm_loss = cross_modal_contrastive_loss(xa_pooled, xv_pooled, temp=0.1)
            else:
                cm_loss = torch.tensor(0.0).to(device)


            cm_weight = 0.1
            loss = main_loss + args.cl_alpha * cl_loss + cm_weight * cm_loss


            loss.backward()
            optimizer.step()

            sample_count += x.shape[0]
            running_loss += loss.item() * x.shape[0]
            running_cl_loss += cl_loss.item() * x.shape[0]

            pred = (y_pred > 0.0).int()
            correct_count += (pred == y).sum().item()

            pbar.set_postfix(
                {
                    "total_loss": f"{loss.item():.4f}",
                    "main_loss": f"{main_loss.item():.4f}",
                    "loss": running_loss / sample_count,
                    "cl_loss": running_cl_loss / sample_count,
                    "acc": correct_count / sample_count,
                }
            )

    return {
        "total_loss": f"{loss.item():.4f}",
        "main_loss": f"{main_loss.item():.4f}",
        "loss": running_loss / sample_count,
        "cl_loss": running_cl_loss / sample_count,
        "acc": correct_count / sample_count,
    }


def val(net, val_loader, loss_fn, device, tqdm_able):
    """
    Test and validate the model.
    """
    net.eval()
    sample_count = 0
    running_loss = 0.0
    TP, FP, TN, FN = 0, 0, 0, 0

    with torch.no_grad():
        with tqdm(
            val_loader, desc="Validating", leave=True, unit="batch", disable=tqdm_able
        ) as pbar:
            for x, y, mask in pbar:
                x, y, mask = x.to(device), y.to(device).unsqueeze(1), mask.to(device)


                y_pred, _, _, _ = net(x, mask)

                loss = loss_fn(y_pred, y.to(torch.float32))

                sample_count += x.shape[0]
                running_loss += loss.item() * x.shape[0]

                pred = (y_pred > 0.0).int()
                TP += torch.sum((pred == 1) & (y == 1)).item()
                FP += torch.sum((pred == 1) & (y == 0)).item()
                TN += torch.sum((pred == 0) & (y == 0)).item()
                FN += torch.sum((pred == 0) & (y == 1)).item()

                l = running_loss / sample_count
                precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
                recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
                f1_score = (
                    2 * (precision * recall) / (precision + recall)
                    if (precision + recall) > 0
                    else 0.0
                )
                accuracy = (TP + TN) / sample_count if sample_count > 0 else 0.0

                pbar.set_postfix(
                    {
                        "loss": l,
                        "acc": accuracy,
                        "precision": precision,
                        "recall": recall,
                        "f1": f1_score,
                    }
                )

    l = running_loss / sample_count
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1_score = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (TP + TN) / sample_count if sample_count > 0 else 0.0
    return {
        "loss": l,
        "acc": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1_score,
    }


def main():
    set_seed(42)
    args = parse_args()


    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    runname = (
        f"{args.dataset}_ep{args.epochs}_bs{args.batch_size}_lr{args.learning_rate}_{timestamp}"
    )

    if args.train:
        run_dir = Path(args.save_dir) / f"{args.dataset}_{args.model_name}" / runname
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = run_dir / "metrics.csv"
        metric_fields = [
            "epoch", "cl_alpha", "train_loss", "train_cl_loss", "train_acc",
            "val_loss", "val_acc", "val_precision", "val_recall", "val_f1",
            "test_loss", "test_acc", "test_precision", "test_recall", "test_f1",
        ]
        with metrics_path.open("w", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=metric_fields).writeheader()


    net = MODEL_REGISTRY[args.model_name](**args.caclmamba)

    net = net.to(args.device[0])
    if len(args.device) > 1:
        net = torch.nn.DataParallel(net, device_ids=args.device)


    if args.train:
        train_loader = get_lmvd_dataloader(args.dataset_root, "train", args.batch_size)
        val_loader = get_lmvd_dataloader(args.dataset_root, "valid", args.batch_size)
    test_loader = get_lmvd_dataloader(args.dataset_root, "test", args.batch_size)

    loss_fn = torch.nn.BCEWithLogitsLoss()

    if args.train:
        optimizer = torch.optim.Adam(net.parameters(), lr=args.learning_rate, weight_decay=1e-3)
        if args.scheduler:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.6, patience=5, verbose=True
            )

    best_val_acc = -1.0
    best_acc_epoch = 0


    if args.load_model_path is not None:
        print(f"Loading weights from {args.load_model_path}...")

        checkpoint = torch.load(args.load_model_path, map_location=args.device[0])

        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            net.load_state_dict(checkpoint['model'])
        else:
            net.load_state_dict(checkpoint)
        print("Weights loaded.")


    if args.test:
        print("Evaluation mode.")
        net.eval()
        with torch.no_grad():

            test_results = val(net, test_loader, loss_fn, args.device[0], args.tqdm_able)
            print("Final Test Results (Manual Load):")
            print(test_results)
        return

    if args.train:
        for epoch in range(args.epochs):

            warmup_epochs = 10
            if epoch < warmup_epochs:

                current_alpha = args.cl_alpha * (epoch + 1) / warmup_epochs
            else:

                current_alpha = args.cl_alpha


            if epoch % 5 == 0 or epoch >= 38:
                print(f"--- Epoch {epoch}: Current CL Alpha = {current_alpha:.4f} ---")


            original_alpha = args.cl_alpha
            args.cl_alpha = current_alpha

            train_results = train_epoch(
                net,
                train_loader,
                loss_fn,
                optimizer,
                args.device[0],
                epoch,
                args.epochs,
                args.tqdm_able,
                args,
            )

            args.cl_alpha = original_alpha

            val_results = val(net, val_loader, loss_fn, args.device[0], args.tqdm_able)
            test_results = val(
                net, test_loader, loss_fn, args.device[0], args.tqdm_able
            )

            metrics = {
                "epoch": epoch,
                "cl_alpha": current_alpha,
                "train_loss": train_results["loss"],
                "train_cl_loss": train_results["cl_loss"],
                "train_acc": train_results["acc"],
                "val_loss": val_results["loss"],
                "val_acc": val_results["acc"],
                "val_precision": val_results["precision"],
                "val_recall": val_results["recall"],
                "val_f1": val_results["f1"],
                "test_loss": test_results["loss"],
                "test_acc": test_results["acc"],
                "test_precision": test_results["precision"],
                "test_recall": test_results["recall"],
                "test_f1": test_results["f1"],
            }
            with metrics_path.open("a", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fieldnames=metric_fields).writerow(metrics)
            print(f"Epoch {epoch}: {metrics}")


            val_score = val_results["f1"]

            if val_score > best_val_acc:
                best_val_acc = val_score
                best_acc_epoch = epoch
                torch.save(
                    net.state_dict(),
                    run_dir / f"{best_acc_epoch}_best.pt",
                )
            if args.scheduler:
                scheduler.step(val_results["loss"])


    with torch.no_grad():
        net.load_state_dict(
            torch.load(
                run_dir / f"{best_acc_epoch}_best.pt",
                map_location=args.device[0],
            )
        )
        net.eval()
        test_results = val(net, test_loader, loss_fn, args.device[0], args.tqdm_able)
        print("Test results:")
        print(test_results)

        with open(os.path.join(args.save_dir, f"{args.dataset}_{args.model_name}_{runname}_best_val.txt"), "w") as f:
            test_result_str = f'Accuracy:{test_results["acc"]}, Precision:{test_results["precision"]}, Recall:{test_results["recall"]}, F1:{test_results["f1"]}, Avg:{(test_results["acc"] + test_results["precision"]+ test_results["recall"]+ test_results["f1"])/4.0}'
            f.write(test_result_str)


if __name__ == "__main__":
    main()
