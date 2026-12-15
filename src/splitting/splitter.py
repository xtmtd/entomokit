"""Dataset splitting utilities."""

import os
import shutil
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


class DuplicateBasenameInSplitError(ValueError):
    """Raised when different source images share a basename within a split."""


def _case_insensitive_destinations(dest_root: Path) -> bool:
    """Return True when copied files land on a case-insensitive filesystem."""
    if sys.platform in {"darwin", "win32"}:
        return True
    if sys.platform.startswith("linux"):
        parts = dest_root.resolve().parts
        # WSL's default automount is /mnt/<drive-letter>. /mnt/wsl and
        # /mnt/wslg are separate (case-sensitive) mounts, so require one letter.
        return (
            len(parts) >= 3
            and parts[0] == os.sep
            and parts[1] == "mnt"
            and len(parts[2]) == 1
            and parts[2].isalpha()
        )
    return False


class DatasetSplitter:
    """Split datasets into train/test/unknown classes."""

    def __init__(self, raw_image_csv: str, out_dir: str = "datasets", seed: int = 42):
        self.raw_image_csv = raw_image_csv
        self.out_dir = Path(out_dir)
        self.seed = seed

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.class_count_dir = self.out_dir / "class_count"
        self.class_count_dir.mkdir(exist_ok=True)

        self.all_data: Optional[pd.DataFrame] = None
        self.class_counts: Optional[pd.DataFrame] = None
        self.total_samples = 0

    def _write_class_count(self, data: pd.DataFrame, filename: str) -> None:
        """Write class count CSV with explicit label/count columns."""
        counts = (
            data["label"].value_counts().rename_axis("label").reset_index(name="count")
        )
        counts.to_csv(self.class_count_dir / filename, index=False)

    def load_data(self) -> None:
        """Load and validate input CSV."""
        if not os.path.exists(self.raw_image_csv):
            raise FileNotFoundError(f"Input file not found: {self.raw_image_csv}")

        self.all_data = pd.read_csv(self.raw_image_csv)
        self.total_samples = len(self.all_data)

        class_counts = self.all_data["label"].value_counts().reset_index()
        class_counts.columns = ["label", "count"]
        self.class_counts = class_counts

        self._write_class_count(self.all_data, "class.count")

        print(f"Loaded {self.total_samples} samples, {len(class_counts)} classes.")

    def split_ratio_mode(
        self,
        unknown_test_sample_ratio: float = 0.0,
        known_test_sample_ratio: float = 0.1,
        val_ratio: float = 0.0,
    ) -> dict:
        """Split dataset using ratio-based mode."""
        if self.all_data is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        known_data = self.all_data.copy()
        test_unknown_data = pd.DataFrame()
        test_known_data = pd.DataFrame()
        train_data = pd.DataFrame()

        if unknown_test_sample_ratio > 0:
            target_unknown = self.total_samples * unknown_test_sample_ratio
            shuffled_classes = self.class_counts.sample(frac=1, random_state=self.seed)
            accumulated = 0
            unknown_labels = []

            for _, row in shuffled_classes.iterrows():
                unknown_labels.append(row["label"])
                accumulated += row["count"]
                if accumulated >= target_unknown:
                    break

            test_unknown_data = self.all_data[
                self.all_data.label.isin(unknown_labels)
            ].reset_index(drop=True)
            known_data = self.all_data[
                ~self.all_data.label.isin(unknown_labels)
            ].reset_index(drop=True)

            test_unknown_data.to_csv(self.out_dir / "test.unknown.csv", index=False)
            self._write_class_count(test_unknown_data, "class.test.unknown.count")
        else:
            print("Skip unknown ratio split, ratio=0")

        if len(known_data) > 0:
            train_idx = (
                known_data.groupby("label", group_keys=False)
                .sample(frac=1 - known_test_sample_ratio, random_state=self.seed)
                .index
            )
            train_data = known_data.loc[train_idx].reset_index(drop=True)
            test_known_data = known_data.drop(train_idx).reset_index(drop=True)

            train_data.to_csv(self.out_dir / "train.csv", index=False)
            test_known_data.to_csv(self.out_dir / "test.known.csv", index=False)

            self._write_class_count(train_data, "class.train.count")
            self._write_class_count(test_known_data, "class.test.known.count")
        else:
            print("No known data after unknown split.")

        val_data = pd.DataFrame()
        if val_ratio > 0 and len(train_data) > 0:
            val_idx = (
                train_data.groupby("label", group_keys=False)
                .sample(frac=val_ratio, random_state=self.seed)
                .index
            )
            val_data = train_data.loc[val_idx].reset_index(drop=True)
            train_data = train_data.drop(val_idx).reset_index(drop=True)
            train_data.to_csv(self.out_dir / "train.csv", index=False)
            self._write_class_count(train_data, "class.train.count")
            val_data.to_csv(self.out_dir / "val.csv", index=False)
            self._write_class_count(val_data, "class.val.count")

        return {
            "test_unknown": len(test_unknown_data),
            "test_known": len(test_known_data),
            "train": len(train_data),
            "val": len(val_data),
        }

    def split_count_mode(
        self,
        unknown_test_sample_count: int = 0,
        known_test_sample_count: int = 0,
        min_count_per_class: int = 0,
        max_count_per_class: Optional[int] = None,
        val_count: int = 0,
    ) -> dict:
        """Split dataset using count-based mode."""
        if self.all_data is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        df = self.all_data.copy()
        np.random.seed(self.seed)

        test_unknown_data = pd.DataFrame()
        test_known_data = pd.DataFrame()
        train_data = pd.DataFrame()

        if unknown_test_sample_count > 0:
            target_unknown = unknown_test_sample_count
            shuffled_classes = self.class_counts.sample(frac=1, random_state=self.seed)
            accumulated = 0
            unknown_labels = []

            for _, row in shuffled_classes.iterrows():
                unknown_labels.append(row["label"])
                accumulated += row["count"]
                if accumulated >= target_unknown:
                    break

            test_unknown_data = df[df.label.isin(unknown_labels)].reset_index(drop=True)
            df = df[~df.label.isin(unknown_labels)].reset_index(drop=True)

            test_unknown_data.to_csv(self.out_dir / "test.unknown.csv", index=False)
            self._write_class_count(test_unknown_data, "class.test.unknown.count")

        if known_test_sample_count > 0:
            target_known = known_test_sample_count
            known_test_samples = []
            accumulated = 0

            for lbl, group in df.groupby("label"):
                group = group.sample(frac=1, random_state=self.seed)
                for idx, row in group.iterrows():
                    known_test_samples.append(row)
                    accumulated += 1
                    if accumulated >= target_known:
                        break
                if accumulated >= target_known:
                    break

            test_known_data = pd.DataFrame(known_test_samples)
            remain_df = df.drop(test_known_data.index, errors="ignore").reset_index(
                drop=True
            )
        else:
            test_known_data = pd.DataFrame()
            remain_df = df.copy()

        if len(test_known_data) > 0:
            test_known_data.to_csv(self.out_dir / "test.known.csv", index=False)
            self._write_class_count(test_known_data, "class.test.known.count")

        train_rows = []
        for lbl, group in remain_df.groupby("label"):
            n = len(group)
            if n < min_count_per_class:
                continue
            if max_count_per_class is not None:
                take = min(n, max_count_per_class)
            else:
                take = n
            sampled = group.sample(n=take, random_state=self.seed)
            train_rows.append(sampled)

        if len(train_rows) > 0:
            train_data = pd.concat(train_rows).reset_index(drop=True)
            train_data.to_csv(self.out_dir / "train.csv", index=False)
            self._write_class_count(train_data, "class.train.count")

        val_data = pd.DataFrame()
        if val_count > 0 and len(train_data) > 0:
            val_rows = []
            val_indices = []
            accumulated = 0
            for lbl, group in train_data.groupby("label"):
                group = group.sample(frac=1, random_state=self.seed)
                for idx, row in group.iterrows():
                    val_rows.append(row)
                    val_indices.append(idx)
                    accumulated += 1
                    if accumulated >= val_count:
                        break
                if accumulated >= val_count:
                    break
            if val_rows:
                val_data = pd.DataFrame(val_rows).reset_index(drop=True)
                train_data = train_data.drop(val_indices, errors="ignore").reset_index(
                    drop=True
                )
                train_data.to_csv(self.out_dir / "train.csv", index=False)
                self._write_class_count(train_data, "class.train.count")
                val_data.to_csv(self.out_dir / "val.csv", index=False)
                self._write_class_count(val_data, "class.val.count")

        return {
            "test_unknown": len(test_unknown_data),
            "test_known": len(test_known_data),
            "train": len(train_data),
            "val": len(val_data),
        }

    def _copy_images(self, images_dir: Path, splits: dict) -> None:
        """Copy images flat, rejecting duplicate basenames within each split."""
        duplicate_messages: list[str] = []
        case_insensitive_dest = _case_insensitive_destinations(
            self.out_dir / "images"
        )

        # Check all splits for duplicate basenames before copying images.
        for split_name, df in splits.items():
            if df is None or df.empty:
                continue
            sources_by_basename: dict[str, tuple[str, dict[str, str]]] = {}
            for image_path in df["image"]:
                source_value = Path(image_path)
                src = images_dir / source_value
                if not src.exists():
                    continue
                basename = source_value.name
                if case_insensitive_dest:
                    basename_key = os.path.normcase(basename).casefold()
                else:
                    basename_key = basename
                source_key = os.path.normcase(
                    os.path.normpath(str(src.resolve()))
                )
                entry = sources_by_basename.setdefault(
                    basename_key, (basename, {})
                )
                entry[1].setdefault(source_key, str(image_path))

            for basename, sources in sorted(
                sources_by_basename.values(),
                key=lambda entry: os.path.normcase(entry[0]),
            ):
                if len(sources) > 1:
                    source_list = ", ".join(sorted(sources.values()))
                    duplicate_messages.append(
                        f"duplicate basenames in split {split_name}: "
                        f"{basename} -> {source_list}"
                    )

        if duplicate_messages:
            raise DuplicateBasenameInSplitError("\n".join(duplicate_messages))

        images_root = self.out_dir / "images"
        for split_name, df in splits.items():
            if df is None or df.empty:
                continue
            split_dir = images_root / split_name
            split_dir_created = False
            for image_path in df["image"]:
                src = images_dir / image_path
                if not src.exists():
                    continue
                if not split_dir_created:
                    split_dir.mkdir(parents=True, exist_ok=True)
                    split_dir_created = True
                shutil.copy2(src, split_dir / Path(image_path).name)

    def split(
        self,
        mode: str = "ratio",
        unknown_test_ratio: float = 0.0,
        known_test_ratio: float = 0.1,
        unknown_test_count: int = 0,
        known_test_count: int = 0,
        min_count_per_class: int = 0,
        max_count_per_class: Optional[int] = None,
        val_ratio: float = 0.0,
        val_count: int = 0,
        copy_images: bool = False,
        images_dir: Optional[Path] = None,
    ) -> dict:
        """Split dataset into train/test sets.

        Args:
            mode: Split mode - 'ratio' or 'count'
            unknown_test_ratio: Ratio of samples for unknown test classes
            known_test_ratio: Ratio of known class samples for test
            unknown_test_count: Number of samples for unknown test classes
            known_test_count: Number of samples for known test classes
            min_count_per_class: Minimum samples per class for train
            max_count_per_class: Maximum samples per class for train
            val_ratio: Val split ratio (from train). 0 = no val split.
            val_count: Val split count (from train). 0 = no val split.
            copy_images: If True, copy images into out_dir/images/{split}/ subdirs.
            images_dir: Source image directory (required when copy_images=True).

        Returns:
            Dictionary with split statistics
        """
        self.load_data()

        if mode == "ratio":
            results = self.split_ratio_mode(
                unknown_test_sample_ratio=unknown_test_ratio,
                known_test_sample_ratio=known_test_ratio,
                val_ratio=val_ratio,
            )
        elif mode == "count":
            results = self.split_count_mode(
                unknown_test_sample_count=unknown_test_count,
                known_test_sample_count=known_test_count,
                min_count_per_class=min_count_per_class,
                max_count_per_class=max_count_per_class,
                val_count=val_count,
            )
        else:
            raise ValueError(f"Invalid mode: {mode}. Use 'ratio' or 'count'.")

        if copy_images and images_dir is not None:
            # Build splits dict from saved CSVs
            splits = {}
            for split_name, csv_name in [
                ("train", "train.csv"),
                ("val", "val.csv"),
                ("test_known", "test.known.csv"),
                ("test_unknown", "test.unknown.csv"),
            ]:
                csv_file = self.out_dir / csv_name
                if csv_file.exists():
                    splits[split_name] = pd.read_csv(csv_file)
            self._copy_images(images_dir, splits)

        return results
