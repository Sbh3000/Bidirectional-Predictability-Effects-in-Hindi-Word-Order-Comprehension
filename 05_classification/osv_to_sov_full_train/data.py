"""
Loading + word-order annotation for the OSV -> SOV full-training experiment.

Replicates the annotation logic of the strict-eval notebooks exactly:
  * Ref_ID  -> canonical reference key  '<prefix>__<sentnum>.0'
  * Var_ID  -> used verbatim as the variant key
  * both looked up in the cached word_orders.json
"""

import json
import re
from typing import Dict, Tuple

import pandas as pd

import config


def parse_var_id(var_id: str) -> Tuple[str, str, str]:
    """'1070425029_2__11.0' -> ('1070425029_2', '11', '0'); ('','','') if unparseable."""
    var_id = str(var_id).strip()
    if "__" not in var_id:
        return ("", "", "")
    prefix, rhs = var_id.split("__", 1)
    if "." in rhs:
        sentnum, varnum = rhs.split(".", 1)
    else:
        sentnum, varnum = rhs, "0"
    return prefix, sentnum.strip(), varnum.strip()


def ref_id_from_var_id(var_id: str) -> str:
    """Map any id in a group onto the canonical reference id ('...__11.0')."""
    prefix, sentnum, _ = parse_var_id(str(var_id))
    return f"{prefix}__{sentnum}.0" if prefix else str(var_id)


def load_word_orders() -> Tuple[Dict[str, str], Dict[str, str]]:
    with open(config.WORD_ORDER_JSON, "r", encoding="utf-8") as fh:
        cache = json.load(fh)
    return cache["references"], cache["variants"]


def load_features(lm: str) -> pd.DataFrame:
    """Load one Joachims feature matrix and annotate reference/variant word order."""
    ref_orders, var_orders = load_word_orders()

    df = pd.read_csv(config.FEATURE_CSVS[lm])
    df["ref_key"] = df["Ref_ID"].apply(
        lambda x: ref_id_from_var_id(x) if pd.notna(x) else None
    )
    df["var_key"] = df["Var_ID"].astype(str).str.strip()
    df["ref_order"] = df["ref_key"].map(ref_orders).fillna("UNK")
    df["var_order"] = df["var_key"].map(var_orders).fillna("UNK")
    return df


def test_mask(df: pd.DataFrame) -> pd.Series:
    """Strict evaluation subset: OSV reference -> SOV variant."""
    return (df["ref_order"] == config.TEST_REF_ORDER) & (
        df["var_order"] == config.TEST_VAR_ORDER
    )


def split(df: pd.DataFrame, condition: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return (train_df, test_df) for one training condition.

    The test set is the same 'OSV reference -> SOV variant' subset in all three
    conditions; only the training set differs.
    """
    mask = test_mask(df)
    test_df = df[mask].copy()
    test_groups = test_df["Group_ID"].unique()

    if condition == "strict_holdout":
        train_df = df[~df["Group_ID"].isin(test_groups)].copy()
    elif condition == "all_train":
        train_df = df.copy()
    elif condition == "group_included":
        train_df = df[~mask].copy()
    else:
        raise ValueError(f"unknown condition: {condition!r}")

    return train_df, test_df


_TEXT_CACHE = None


def id_to_text() -> Dict[str, str]:
    """Sentence-id -> Devanagari text, loaded once and memoised."""
    global _TEXT_CACHE
    if _TEXT_CACHE is None:
        df = pd.read_csv(config.SURPRISAL_CSV, usecols=["Sentence ID", "Text"])
        _TEXT_CACHE = dict(zip(df["Sentence ID"].astype(str), df["Text"]))
    return _TEXT_CACHE
