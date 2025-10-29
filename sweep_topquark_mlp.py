#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""sweep_topquark_mlp.py

# Author:
Richard Bruce Baxter - Copyright (c) 2025 Baxter AI (baxterai.com)

# License:
MIT License

# Installation:
conda create -n pytorchsenv
source activate pytorchsenv
conda install python
pip install datasets
pip install torch
pip install torchvision
pip install --index-url https://download.pytorch.org/whl/cu124 torchaudio==2.6.0
pip install scikit-learn
pip install pandas

# Usage:
source activate pytorchsenv
python sweep_topquark_mlp.py \
  --dataset lewtun/top_quark_tagging \
  --train_split train --val_split validation --test_split test \
  --label is_signal_new \
  --layers 1 2 3 4 5 6 \
  --widths 64 128 256 512 1024 \
  --repeats 3 \
  --batch_size 4096 --lr 3e-4 --patience 5

# Description:
Top Quark Tagging dataset benchmark

"""

import argparse
import json
import os
import random
from datetime import datetime
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

# Hugging Face Datasets (no internet if you've pre-cached)
from datasets import load_dataset, DatasetDict, ClassLabel

# ----------------------------
# Utils
# ----------------------------

def setSeeds(seed: int):
	# Make runs as deterministic as feasible
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = False

def listNumericColumns(example: dict, labelCol: str, featureWhitelist: Optional[List[str]]):
	def is_numeric(value) -> bool:
		if isinstance(value, (int, float, np.integer, np.floating, bool)):
			return True
		if isinstance(value, (list, tuple, np.ndarray)):
			arr = np.asarray(value)
			return arr.dtype.kind in {"b", "i", "u", "f"}
		return False

	cols = []
	excluded = []
	for name, value in example.items():
		if name == labelCol:
			continue
		if featureWhitelist is not None and name not in featureWhitelist:
			continue
		if featureWhitelist is None:
			name_lower = name.lower()
			if any(sub in name_lower for sub in ["truth", "is_signal", "label", "target"]):
				excluded.append(name)
				continue
			if name_lower in {"ttv"}:
				excluded.append(name)
				continue
		if is_numeric(value):
			cols.append(name)
	return cols, excluded

def inferLabelColumn(ds) -> str:
	candidates = ["label", "is_signal", "signal", "target", "y"]
	for c in candidates:
		if c in ds.column_names:
			return c
	# Last resort: try to guess boolean/binary
	for c in ds.column_names:
		unique = set(ds[c][:1000])
		if unique.issubset({0, 1, True, False}):
			return c
	raise ValueError("Could not infer label column; please pass --label")

def make_label_binarizer(feature, raw_values) -> Callable[[List], np.ndarray]:
	values = np.asarray(raw_values)
	if values.size == 0:
		raise ValueError("Label column appears to be empty.")

	def as_array(x):
		return np.asarray(x)

	if isinstance(feature, ClassLabel):
		if feature.num_classes != 2:
			raise ValueError(f"ClassLabel with {feature.num_classes} classes is not binary.")
		names = feature.names or []
		pos_idx = None
		names_lower = [name.lower() for name in names]
		for candidate in ["signal", "sig", "top", "t", "true", "yes", "1"]:
			if candidate in names_lower:
				pos_idx = names_lower.index(candidate)
				break
		if pos_idx is None:
			pos_idx = 1
		def _binarize(x):
			return (as_array(x).astype(np.int64) == pos_idx).astype(np.int64)
		return _binarize

	if values.dtype.kind in {"b"}:
		return lambda x: as_array(x).astype(np.int64)

	unique = np.unique(values)
	if unique.size < 2:
		raise ValueError("Label column must contain at least two unique values for binary classification.")
	if values.dtype.kind in {"i", "u"}:
		if set(unique.tolist()).issubset({0, 1}):
			return lambda x: as_array(x).astype(np.int64)
		pos_val = unique.max()
		return lambda x: (as_array(x).astype(np.int64) == pos_val).astype(np.int64)
	if values.dtype.kind in {"f"}:
		pos_val = unique.max()
		return lambda x: (as_array(x).astype(np.float32) == float(pos_val)).astype(np.int64)

	# Fall back to string/object values
	pos_val = None
	for candidate in ["signal", "sig", "top", "t", "true", "yes", "1"]:
		for val in unique:
			if str(val).lower() == candidate:
				pos_val = val
				break
		if pos_val is not None:
			break
	if pos_val is None:
		pos_val = unique[1]
	return lambda x: (np.asarray(x) == pos_val).astype(np.int64)

def stratifiedSplit(dset, labels: np.ndarray, test_size: float, seed: int):
	if not 0 < test_size < 1:
		raise ValueError("test_size must be between 0 and 1 for stratified split.")
	y = np.asarray(labels).astype(np.int64)
	if y.ndim != 1:
		raise ValueError("Labels must be a 1D array for stratified splitting.")
	classes = np.unique(y)
	if classes.size != 2:
		raise ValueError("Stratified split expects binary labels.")
	rng = np.random.RandomState(seed)
	train_indices = []
	val_indices = []
	for cls in classes:
		idx = np.where(y == cls)[0]
		if idx.size == 0:
			continue
		rng.shuffle(idx)
		n_val = int(np.floor(idx.size * test_size))
		if n_val == 0 and idx.size > 1:
			n_val = 1
		if n_val >= idx.size:
			n_val = idx.size - 1
		val_indices.append(idx[:n_val])
		train_indices.append(idx[n_val:])
	if not train_indices or not val_indices:
		raise ValueError("Failed to create a non-empty stratified split; check dataset balance or adjust test_size.")
	train_idx = np.concatenate(train_indices)
	val_idx = np.concatenate(val_indices)
	if train_idx.size == 0 or val_idx.size == 0:
		raise ValueError("Stratified split produced an empty partition; adjust --val_fraction or verify dataset labels.")
	return dset.select(train_idx), dset.select(val_idx)

def computeClassWeight(y: np.ndarray) -> Optional[float]:
	# Return pos_weight for BCEWithLogitsLoss if class imbalance exists
	n_pos = (y == 1).sum()
	n_neg = (y == 0).sum()
	if n_pos == 0 or n_neg == 0:
		return None
	return float(n_neg / max(1, n_pos))

def stackFeatures(dataset, columns: List[str]) -> np.ndarray:
	arrays = []
	for col in columns:
		column_data = dataset[col]
		values = np.asarray(column_data)
		if values.dtype == object or values.dtype.kind not in {"f", "i", "u", "b"}:
			values = np.array(column_data, dtype=np.float32)
		else:
			values = values.astype(np.float32, copy=False)
		if values.ndim == 1:
			values = values.reshape(-1, 1)
		else:
			values = values.reshape(values.shape[0], -1)
		arrays.append(values)
	if not arrays:
		raise ValueError("No feature columns available to stack.")
	return np.concatenate(arrays, axis=1)

def seed_worker(worker_id: int):
	worker_seed = (torch.initial_seed() + worker_id) % 2**32
	np.random.seed(worker_seed)
	random.seed(worker_seed)

class NPDataset(Dataset):
	def __init__(self, X: np.ndarray, y: np.ndarray):
		self.X = X.astype(np.float32)
		self.y = y.astype(np.float32)

	def __len__(self):
		return self.X.shape[0]

	def __getitem__(self, i):
		return self.X[i], self.y[i]

class MLP(nn.Module):
	def __init__(self, in_dim: int, hidden: int, layers: int, dropout: float = 0.0):
		super().__init__()
		blocks = []
		prev = in_dim
		for _ in range(layers):
			blocks.append(nn.Linear(prev, hidden))
			blocks.append(nn.ReLU(inplace=True))
			if dropout > 0:
				blocks.append(nn.Dropout(p=dropout))
			prev = hidden
		self.backbone = nn.Sequential(*blocks) if blocks else nn.Identity()
		self.head = nn.Linear(prev, 1)

	def forward(self, x):
		z = self.backbone(x)
		logits = self.head(z)
		return logits.squeeze(-1)

def accuracyFromLogits(logits: torch.Tensor, y: torch.Tensor) -> float:
	probs = torch.sigmoid(logits)
	preds = (probs >= 0.5).float()
	return (preds == y).float().mean().item()

def rocAUCFromLogits(logits: torch.Tensor, y: torch.Tensor) -> float:
	try:
		from sklearn.metrics import roc_auc_score
	except Exception:
		return float("nan")
	with torch.no_grad():
		probs = torch.sigmoid(logits).cpu().numpy()
		y_true = y.cpu().numpy()
		if np.unique(y_true).size < 2:
			return float("nan")
		return float(roc_auc_score(y_true, probs))

def trainOne(config: dict, data: Dict[str, DataLoader], device: torch.device):
	setSeeds(config["seed"])
	model = MLP(config["in_dim"], config["hidden"], config["layers"], config["dropout"]).to(device)
	optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
	scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, verbose=False)

	pos_weight = None
	if config["use_pos_weight"] and config["train_pos_weight"] is not None:
		pos_weight = torch.tensor([config["train_pos_weight"]], dtype=torch.float32, device=device)
	criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

	best_val = float("inf")
	best_state = None
	best_epoch = -1
	best_val_acc = None
	best_val_auc = None
	best_val_loss = None
	min_delta = config.get("min_delta", 1e-6)
	patience = config["patience"]
	if patience is None or patience <= 0:
		patience = config["max_epochs"]
	epochs_without_improve = 0
	run_name = config.get("run_name", "Run")
	disable_tqdm = config.get("disable_tqdm", False)

	for epoch in range(config["max_epochs"]):
		# Train
		model.train()
		train_loss_sum = 0.0
		train_correct = 0.0
		train_count = 0
		train_bar = tqdm(
			data["train"],
			desc=f"{run_name} train {epoch + 1}/{config['max_epochs']}",
			leave=False,
			disable=disable_tqdm,
		)
		for xb, yb in train_bar:
			xb = xb.to(device, non_blocking=True)
			yb = yb.to(device, non_blocking=True)
			logits = model(xb)
			loss = criterion(logits, yb)

			with torch.no_grad():
				probs = torch.sigmoid(logits.detach())
				preds = (probs >= 0.5).float()
				batch_correct = (preds == yb).sum().item()

			optimizer.zero_grad()
			loss.backward()
			optimizer.step()
			batch_size = xb.size(0)
			train_loss_sum += loss.item() * batch_size
			train_correct += batch_correct
			train_count += batch_size
			avg_loss = train_loss_sum / max(1, train_count)
			avg_acc = train_correct / max(1, train_count)
			train_bar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.4f}")
		train_bar.close()

		# Validate
		model.eval()
		with torch.no_grad():
			val_logits_list, val_y_list = [], []
			val_loss_sum = 0.0
			val_correct = 0.0
			val_count = 0
			val_bar = tqdm(
				data["val"],
				desc=f"{run_name} val {epoch + 1}/{config['max_epochs']}",
				leave=False,
				disable=disable_tqdm,
			)
			for xb, yb in val_bar:
				xb = xb.to(device, non_blocking=True)
				yb = yb.to(device, non_blocking=True)
				batch_logits = model(xb)
				val_logits_list.append(batch_logits.detach().cpu())
				val_y_list.append(yb.detach().cpu())
				batch_loss = criterion(batch_logits, yb).item()
				probs = torch.sigmoid(batch_logits.detach())
				preds = (probs >= 0.5).float()
				batch_correct = (preds == yb).sum().item()
				batch_size = xb.size(0)
				val_loss_sum += batch_loss * batch_size
				val_correct += batch_correct
				val_count += batch_size
				avg_loss = val_loss_sum / max(1, val_count)
				avg_acc = val_correct / max(1, val_count)
				val_bar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.4f}")
			val_bar.close()
			val_logits = torch.cat(val_logits_list, dim=0)
			val_y = torch.cat(val_y_list, dim=0)
			val_loss = val_loss_sum / max(1, val_count)
			val_acc = val_correct / max(1, val_count)
			val_auc = rocAUCFromLogits(val_logits, val_y)

		scheduler.step(val_loss)

		if val_loss + min_delta < best_val:
			best_val = val_loss
			best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
			best_epoch = epoch
			best_val_loss = val_loss
			best_val_acc = val_acc
			best_val_auc = val_auc
			epochs_without_improve = 0
		else:
			epochs_without_improve += 1

		if epochs_without_improve >= patience:
			break

	# Load best
	if best_state is not None:
		model.load_state_dict(best_state)

	# Test
	model.eval()
	with torch.no_grad():
		test_logits_list, test_y_list = [], []
		test_loss_sum = 0.0
		test_correct = 0.0
		test_count = 0
		test_bar = tqdm(
			data["test"],
			desc=f"{run_name} test",
			leave=False,
			disable=disable_tqdm,
		)
		for xb, yb in test_bar:
			xb = xb.to(device, non_blocking=True)
			yb = yb.to(device, non_blocking=True)
			batch_logits = model(xb)
			test_logits_list.append(batch_logits.detach().cpu())
			test_y_list.append(yb.detach().cpu())
			batch_loss = criterion(batch_logits, yb).item()
			probs = torch.sigmoid(batch_logits.detach())
			preds = (probs >= 0.5).float()
			batch_correct = (preds == yb).sum().item()
			batch_size = xb.size(0)
			test_loss_sum += batch_loss * batch_size
			test_correct += batch_correct
			test_count += batch_size
			avg_loss = test_loss_sum / max(1, test_count)
			avg_acc = test_correct / max(1, test_count)
			test_bar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.4f}")
		test_bar.close()
		test_logits = torch.cat(test_logits_list, dim=0)
		test_y = torch.cat(test_y_list, dim=0)

	test_loss = test_loss_sum / max(1, test_count)
	test_acc = test_correct / max(1, test_count)
	test_auc = rocAUCFromLogits(test_logits, test_y)

	return {
		"best_epoch": best_epoch,
		"val_loss": best_val_loss,
		"val_acc": best_val_acc,
		"val_auc": best_val_auc,
		"test_loss": test_loss,
		"test_acc": test_acc,
		"test_auc": test_auc,
	}

def main():
	parser = argparse.ArgumentParser(description="Top-Quark MLP sweep (layers × width) with early stopping")
	parser.add_argument("--dataset", type=str, default="lewtun/top_quark_tagging", help="HF dataset path")
	parser.add_argument("--train_split", type=str, default="train", help="train split name")
	parser.add_argument("--val_split", type=str, default="validation", help="validation split name (or '' to split from train)")
	parser.add_argument("--test_split", type=str, default="test", help="test split name")
	parser.add_argument("--label", type=str, default="", help="label column (auto if empty)")
	parser.add_argument("--features_json", type=str, default="", help="optional JSON list of feature names to keep (TopoDNN-like)")
	parser.add_argument("--batch_size", type=int, default=4096)
	parser.add_argument("--lr", type=float, default=3e-4)
	parser.add_argument("--weight_decay", type=float, default=0.0)
	parser.add_argument("--dropout", type=float, default=0.0)
	parser.add_argument("--max_epochs", type=int, default=50)
	parser.add_argument("--patience", type=int, default=5, help="early stopping patience")
	parser.add_argument("--layers", type=int, nargs="+", default=[1,2,3,4,5,6])
	parser.add_argument("--widths", type=int, nargs="+", default=[64,128,256,512,1024])
	parser.add_argument("--repeats", type=int, default=1, help="retrain repeats per (layers,width)")
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--num_workers", type=int, default=4)
	parser.add_argument("--no_pos_weight", action="store_true", help="disable class weighting")
	parser.add_argument("--out_dir", type=str, default="sweep_results")
	parser.add_argument("--val_fraction", type=float, default=0.1, help="fraction for stratified val split if val_split missing")
	args = parser.parse_args()

	if not args.layers:
		raise ValueError("Please provide at least one layer value via --layers.")
	if not args.widths:
		raise ValueError("Please provide at least one hidden width via --widths.")
	if args.repeats <= 0:
		raise ValueError("--repeats must be a positive integer.")
	if args.batch_size <= 0:
		raise ValueError("--batch_size must be positive.")
	if args.max_epochs <= 0:
		raise ValueError("--max_epochs must be positive.")
	if args.num_workers < 0:
		raise ValueError("--num_workers must be non-negative.")

	os.makedirs(args.out_dir, exist_ok=True)
	setSeeds(args.seed)

	# Load dataset
	ds = load_dataset(args.dataset)
	if isinstance(ds, DatasetDict):
		dataset_dict = ds
	else:
		raise ValueError("Expected a DatasetDict with predefined splits.")

	# Prepare splits
	has_val = bool(args.val_split) and args.val_split in dataset_dict
	if args.train_split not in dataset_dict:
		raise ValueError(f"Train split '{args.train_split}' not found. Available: {list(dataset_dict.keys())}")
	if args.test_split not in dataset_dict:
		raise ValueError(f"Test split '{args.test_split}' not found. Available: {list(dataset_dict.keys())}")

	train_ds = dataset_dict[args.train_split]
	test_ds = dataset_dict[args.test_split]
	if len(train_ds) == 0:
		raise ValueError("Train split is empty.")
	if len(test_ds) == 0:
		raise ValueError("Test split is empty.")

	# Infer/confirm label col
	labelCol = args.label.strip() if args.label else inferLabelColumn(train_ds)
	if labelCol not in train_ds.column_names:
		raise ValueError(f"Label column '{labelCol}' not found in train split.")

	train_labels_full = train_ds[labelCol]
	label_binarizer = make_label_binarizer(train_ds.features[labelCol], train_labels_full)

	if has_val:
		val_ds = dataset_dict[args.val_split]
		if len(val_ds) == 0:
			raise ValueError("Validation split is empty.")
	else:
		val_fraction = args.val_fraction
		if not 0 < val_fraction < 0.5:
			raise ValueError("--val_fraction must be between 0 and 0.5 for a sensible validation split.")
		binary_labels = label_binarizer(train_labels_full)
		train_ds, val_ds = stratifiedSplit(train_ds, binary_labels, val_fraction, args.seed)

	# Refresh raw labels after any split
	train_labels = train_ds[labelCol]
	val_labels = val_ds[labelCol]
	test_labels = test_ds[labelCol]

	# Optional feature whitelist
	featureWhitelist = None
	if args.features_json:
		with open(args.features_json, "r") as f:
			featureWhitelist = json.load(f)
		if not isinstance(featureWhitelist, list) or not all(isinstance(item, str) for item in featureWhitelist):
			raise ValueError("--features_json must contain a JSON list of feature names (strings).")
		missing = sorted({feat for feat in featureWhitelist if feat not in train_ds.column_names})
		if missing:
			raise ValueError(f"Features from whitelist not found in dataset: {missing}")

	# Determine numeric feature columns (based on a single example)
	example = train_ds[0]
	feat_cols, auto_excluded = listNumericColumns(example, labelCol, featureWhitelist)
	if len(feat_cols) == 0:
		raise ValueError("No numeric feature columns found. Provide --features_json or check dataset schema.")
	if featureWhitelist is not None:
		non_numeric = [feat for feat in featureWhitelist if feat not in feat_cols]
		if non_numeric:
			raise ValueError(f"Whitelist contains non-numeric features: {non_numeric}")
		feat_cols = [feat for feat in featureWhitelist if feat in feat_cols]
	elif auto_excluded:
		print(f"Excluded potential label/leakage columns: {sorted(auto_excluded)}")

	# Convert to numpy
	X_train = stackFeatures(train_ds, feat_cols)
	X_val = stackFeatures(val_ds, feat_cols)
	X_test = stackFeatures(test_ds, feat_cols)

	y_train = label_binarizer(train_labels).astype(np.int64)
	y_val = label_binarizer(val_labels).astype(np.int64)
	y_test = label_binarizer(test_labels).astype(np.int64)

	# Standardize using train stats
	mean = np.nanmean(X_train, axis=0)
	std = np.nanstd(X_train, axis=0)
	std = np.where(std < 1e-12, 1.0, std)
	X_train = np.nan_to_num((X_train - mean) / std).astype(np.float32)
	X_val = np.nan_to_num((X_val - mean) / std).astype(np.float32)
	X_test = np.nan_to_num((X_test - mean) / std).astype(np.float32)

	# Class weight (pos_weight)
	pos_weight = computeClassWeight(y_train)
	use_pos_weight = (not args.no_pos_weight)

	# Dataloaders
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	if device.type == "cuda":
		try:
			device_name = torch.cuda.get_device_name(device)
		except Exception:
			device_name = "unknown CUDA device"
		print(f"Using device: cuda ({device_name})")
	else:
		print("Using device: cpu")
	pin_memory = device.type == "cuda"

	def make_loader(X, y, shuffle: bool, seed_for_shuffle: int):
		ds_np = NPDataset(X, y.astype(np.float32))
		loader_kwargs = {
			"batch_size": args.batch_size,
			"shuffle": shuffle,
			"num_workers": args.num_workers,
			"pin_memory": pin_memory,
			"drop_last": False,
		}
		if args.num_workers > 0:
			loader_kwargs["worker_init_fn"] = seed_worker
		if shuffle:
			gen = torch.Generator()
			gen.manual_seed(seed_for_shuffle)
			loader_kwargs["generator"] = gen
		return DataLoader(ds_np, **loader_kwargs)

	# Sweep
	rows = []
	run_id = 0
	for L in args.layers:
		for W in args.widths:
			for r in range(args.repeats):
				run_id += 1
				run_seed = args.seed + run_id - 1
				loaders = {
					"train": make_loader(X_train, y_train, shuffle=True, seed_for_shuffle=run_seed),
					"val": make_loader(X_val, y_val, shuffle=False, seed_for_shuffle=run_seed),
					"test": make_loader(X_test, y_test, shuffle=False, seed_for_shuffle=run_seed),
				}
				cfg = {
					"in_dim": X_train.shape[1],
					"hidden": W,
					"layers": L,
					"dropout": args.dropout,
					"lr": args.lr,
					"weight_decay": args.weight_decay,
					"max_epochs": args.max_epochs,
					"patience": args.patience,
					"use_pos_weight": use_pos_weight,
					"train_pos_weight": pos_weight,
					"seed": run_seed,
					"min_delta": 1e-6,
					"run_name": f"L{L}_W{W}_R{r}",
					"disable_tqdm": False,
				}
				result = trainOne(cfg, loaders, device)
				row = {
					"run_id": run_id,
					"layers": L,
					"width": W,
					"repeat": r,
					"seed": run_seed,
					"val_loss": result["val_loss"],
					"val_acc": result["val_acc"],
					"val_auc": result["val_auc"],
					"test_loss": result["test_loss"],
					"test_acc": result["test_acc"],
					"test_auc": result["test_auc"],
				}
				rows.append(row)
				print(json.dumps(row), flush=True)

	# Save results
	import pandas as pd
	if not rows:
		raise RuntimeError("No runs were executed; ensure --layers and --widths contain values.")
	df = pd.DataFrame(rows)
	stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	out_csv = os.path.join(args.out_dir, f"sweep_results_{stamp}.csv")
	df.to_csv(out_csv, index=False)

	# Also produce a pivoted test-accuracy matrix (layers × width)
	pivot = df.groupby(["layers", "width"])["test_acc"].mean().unstack("width").sort_index()
	mat_csv = os.path.join(args.out_dir, f"matrix_test_accuracy_{stamp}.csv")
	pivot.to_csv(mat_csv)

	print(f"\nSaved:\n- {out_csv}\n- {mat_csv}")

if __name__ == "__main__":
	main()
