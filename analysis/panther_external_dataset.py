from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from ete3 import Tree

from analysis.phylo_local import json_default, parse_pandit_families


PANTHER_API_BASE = "https://pantherdb.org/services/oai/pantherdb"
DEFAULT_SEED = 20260802
DEFAULT_SAMPLE_SIZE = 1000
CATALOG_PAGE_SIZE = 1000
SAFE_NEWICK_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


class PantherUnavailableError(RuntimeError):
    """The API repeatedly returned HTTP 200 with an empty resource."""


def frozen_catalog_order(catalog_size: int, seed: int = DEFAULT_SEED) -> np.ndarray:
    if catalog_size < 1:
        raise ValueError("catalog_size must be positive")
    return np.random.default_rng(seed).permutation(catalog_size)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def child_nodes(node: dict[str, Any]) -> list[dict[str, Any]]:
    children = node.get("children", {})
    if not isinstance(children, dict):
        raise ValueError("PANTHER tree children must be an object")
    result = _as_list(children.get("annotation_node"))
    if not all(isinstance(child, dict) for child in result):
        raise ValueError("PANTHER tree child must be an object")
    return result


def _tree_root(tree_payload: dict[str, Any]) -> dict[str, Any]:
    try:
        topology = tree_payload["search"]["tree_topology"]
        root = topology["annotation_node"]
    except (KeyError, TypeError) as error:
        raise ValueError("PANTHER tree response has an unexpected shape") from error
    if not isinstance(root, dict):
        raise ValueError("PANTHER tree root must be an object")
    return root


def _newick_name(value: Any) -> str:
    name = str(value)
    if not SAFE_NEWICK_NAME.fullmatch(name):
        raise ValueError(f"Unsafe PANTHER persistent id: {name!r}")
    return name


def _branch_length(node: dict[str, Any]) -> float:
    value = float(node.get("branch_length", 0.0))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid branch length: {value!r}")
    return value


def panther_tree_to_newick(tree_payload: dict[str, Any]) -> str:
    """Convert the nested PANTHER tree response to a leaf-labelled Newick."""

    def render(node: dict[str, Any], is_root: bool = False) -> str:
        children = child_nodes(node)
        branch = "" if is_root else f":{_branch_length(node):.12g}"
        if children:
            return f"({','.join(render(child) for child in children)}){branch}"
        if node.get("tree_node_type") not in {None, "LEAF"}:
            raise ValueError("A terminal PANTHER node is not marked as a leaf")
        return f"{_newick_name(node['persistent_id'])}{branch}"

    newick = render(_tree_root(tree_payload), is_root=True) + ";"
    tree = Tree(newick, format=1)
    leaves = [leaf.name for leaf in tree.iter_leaves()]
    if len(leaves) < 2 or len(set(leaves)) != len(leaves):
        raise ValueError("PANTHER tree must have at least two unique leaves")
    return newick


def _msa_records(msa_payload: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        records = msa_payload["search"]["MSA_list"]["sequence_info"]
    except (KeyError, TypeError) as error:
        raise ValueError("PANTHER MSA response has an unexpected shape") from error
    records = _as_list(records)
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("PANTHER MSA record must be an object")
    return records


def panther_tree_alignment(sequence: str) -> str:
    """Keep PANTHER tree-building columns and mask its lower-case columns."""
    result = []
    for residue in str(sequence):
        if residue in ".-" or residue.islower():
            result.append("-")
        elif residue.isalpha() or residue == "*":
            result.append(residue.upper())
        else:
            raise ValueError(f"Unexpected PANTHER alignment symbol: {residue!r}")
    return "".join(result)


def panther_raw_sequence(sequence: str) -> str:
    raw = "".join(residue for residue in str(sequence) if residue not in ".-")
    raw = raw.upper()
    if not raw or not all(residue.isalpha() or residue == "*" for residue in raw):
        raise ValueError("PANTHER sequence is empty or contains invalid symbols")
    return raw


def parse_panther_family(
    family_id: str,
    family_name: str,
    tree_payload: dict[str, Any],
    msa_payload: dict[str, Any],
) -> dict[str, Any]:
    newick = panther_tree_to_newick(tree_payload)
    leaf_ids = [leaf.name for leaf in Tree(newick, format=1).iter_leaves()]
    by_id: dict[str, str] = {}
    for record in _msa_records(msa_payload):
        persistent_id = str(record.get("persistent_id", ""))
        if not persistent_id or persistent_id in by_id:
            raise ValueError("PANTHER MSA persistent ids must be unique")
        by_id[persistent_id] = str(record.get("sequence", ""))
    missing = sorted(set(leaf_ids) - set(by_id))
    if missing:
        raise ValueError(f"PANTHER MSA is missing tree leaves: {missing[:3]}")
    aligned = {name: panther_tree_alignment(by_id[name]) for name in leaf_ids}
    lengths = {len(sequence) for sequence in aligned.values()}
    if len(lengths) != 1 or next(iter(lengths), 0) == 0:
        raise ValueError("PANTHER leaf alignments must have one positive length")
    raw = {name: panther_raw_sequence(by_id[name]) for name in leaf_ids}
    return {
        "FAM": family_id,
        "family_name": family_name,
        "APH": newick,
        "ASQ": aligned,
        "RAW": raw,
        "alignment_length": lengths.pop(),
        "msa_records_total": len(by_id),
        "ancestral_msa_records": len(by_id) - len(leaf_ids),
    }


def sequence_digest(sequence: str) -> str:
    return hashlib.sha256(sequence.upper().replace("-", "").replace(".", "").encode()).hexdigest()


def pandit_sequence_digests(
    pandit_path: str | Path,
    rows_path: str | Path,
) -> set[str]:
    rows = pd.read_csv(rows_path, usecols=["FAM"])
    family_ids = rows["FAM"].drop_duplicates().astype(str).tolist()
    families = parse_pandit_families(pandit_path, family_ids)
    return {
        sequence_digest(sequence)
        for family in families.values()
        for sequence in family["ASQ"].values()
    }


def panther_sequence_digests(dataset_dir: str | Path) -> set[str]:
    """Hash every raw sequence in an existing PANTHER sample."""
    dataset_dir = Path(dataset_dir)
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv", usecols=["FAM"])
    return {
        sequence_digest(sequence)
        for family_id in manifest["FAM"].astype(str)
        for sequence in load_panther_family(
            dataset_dir / "families", family_id
        )["RAW"].values()
    }


def _read_json_gz(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json_gz(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))


def _request_json(
    endpoint: str,
    parameters: dict[str, Any],
    cache_path: Path,
    api_base: str = PANTHER_API_BASE,
    retries: int = 5,
) -> dict[str, Any]:
    if cache_path.exists():
        return _read_json_gz(cache_path)
    unavailable_path = cache_path.with_suffix(cache_path.suffix + ".unavailable")
    if unavailable_path.exists():
        raise PantherUnavailableError(unavailable_path.read_text())
    query = urllib.parse.urlencode(parameters)
    url = f"{api_base.rstrip('/')}/{endpoint}?{query}"
    last_error: Exception | None = None
    empty_responses = 0
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "phylogenetic-weighting-research/1.0"},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read()
            if not body.strip():
                empty_responses += 1
                raise ValueError("PANTHER returned an empty HTTP 200 response")
            payload = json.loads(body.decode("utf-8"))
            _write_json_gz(cache_path, payload)
            return payload
        except Exception as error:  # network and malformed response are retried
            last_error = error
            if attempt + 1 < retries:
                time.sleep(2**attempt + random.random())
    if empty_responses == retries:
        message = f"PANTHER resource is consistently empty: {url}"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        unavailable_path.write_text(message)
        raise PantherUnavailableError(message) from last_error
    raise RuntimeError(f"PANTHER request failed: {url}") from last_error


def fetch_panther_catalog(
    cache_dir: str | Path,
    api_base: str = PANTHER_API_BASE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cache_dir = Path(cache_dir)
    first = _request_json(
        "supportedpantherfamilies",
        {"startIndex": 1},
        cache_dir / "catalog_start_00001.json.gz",
        api_base=api_base,
    )
    search = first["search"]
    total = int(search["number_of_families"])
    version = int(search["product"]["version"])
    page_count = math.ceil(total / CATALOG_PAGE_SIZE)
    rows = []
    for page in range(1, page_count + 1):
        start_index = (page - 1) * CATALOG_PAGE_SIZE + 1
        payload = first if page == 1 else _request_json(
            "supportedpantherfamilies",
            {"startIndex": start_index},
            cache_dir / f"catalog_start_{start_index:05d}.json.gz",
            api_base=api_base,
        )
        rows.extend(payload["search"]["panther_family_subfam_list"]["family"])
    catalog = pd.DataFrame(rows).drop_duplicates("family_id").sort_values("family_id")
    if len(catalog) != total:
        raise AssertionError(f"Expected {total} PANTHER families, found {len(catalog)}")
    metadata = {
        "source": "PANTHERDB",
        "version": version,
        "catalog_family_count": total,
        "catalog_page_count": page_count,
        "api_base": api_base,
    }
    return catalog.reset_index(drop=True), metadata


def _download_family_payloads(
    family_id: str,
    raw_cache_dir: Path,
    api_base: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tree = _request_json(
        "treeinfo",
        {"family": family_id},
        raw_cache_dir / f"{family_id}.tree.json.gz",
        api_base=api_base,
    )
    msa = _request_json(
        "familymsa",
        {"family": family_id},
        raw_cache_dir / f"{family_id}.msa.json.gz",
        api_base=api_base,
    )
    return tree, msa


def _family_manifest_row(
    family: dict[str, Any],
    old_sequence_digests: set[str],
) -> dict[str, Any]:
    raw_lengths = np.asarray([len(value) for value in family["RAW"].values()])
    raw_digests = [sequence_digest(value) for value in family["RAW"].values()]
    tree = Tree(family["APH"], format=1)
    return {
        "FAM": family["FAM"],
        "family_name": family["family_name"],
        "ANO": len(family["RAW"]),
        "alignment_length": family["alignment_length"],
        "raw_length_min": int(raw_lengths.min()),
        "raw_length_median": float(np.median(raw_lengths)),
        "raw_length_mean": float(raw_lengths.mean()),
        "raw_length_max": int(raw_lengths.max()),
        "tree_total_length": float(sum(max(float(node.dist), 0.0) for node in tree.iter_descendants())),
        "ancestral_msa_records": family["ancestral_msa_records"],
        "exact_sequence_overlap_count": sum(digest in old_sequence_digests for digest in raw_digests),
        "within_family_duplicate_sequences": len(raw_digests) - len(set(raw_digests)),
    }


def stratified_family_split(
    manifest: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Create a deterministic 60/20/20 split balanced over log family size."""
    if manifest["FAM"].duplicated().any() or len(manifest) < 10:
        raise ValueError("A split needs at least ten unique families")
    result = manifest[["FAM", "ANO"]].copy()
    bins = pd.qcut(np.log1p(result["ANO"]), q=min(10, len(result)), duplicates="drop")
    rng = np.random.default_rng(seed)
    labels = pd.Series(index=result.index, dtype=object)
    for _, index in result.groupby(bins, observed=True).groups.items():
        shuffled = rng.permutation(np.asarray(list(index), dtype=int))
        n = len(shuffled)
        n_train = int(round(0.60 * n))
        n_validation = int(round(0.20 * n))
        labels.loc[shuffled[:n_train]] = "train"
        labels.loc[shuffled[n_train : n_train + n_validation]] = "validation"
        labels.loc[shuffled[n_train + n_validation :]] = "test"
    result["split"] = labels
    result["log_size_stratum"] = bins.astype(str)
    return result.sort_values("FAM").reset_index(drop=True)


def build_panther_sample(
    output_dir: str | Path,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    workers: int = 4,
    pandit_path: str | Path | None = None,
    pandit_rows_path: str | Path | None = None,
    reference_panther_dir: str | Path | Iterable[str | Path] | None = None,
    minimum_sampling_rank: int = 0,
    fixed_split: str | None = None,
    api_base: str = PANTHER_API_BASE,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    raw_cache_dir = output_dir / "raw_api"
    family_dir = output_dir / "families"
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog, source_metadata = fetch_panther_catalog(raw_cache_dir, api_base=api_base)
    catalog.to_csv(output_dir / "catalog.csv", index=False)
    if not 1 <= sample_size <= len(catalog):
        raise ValueError("sample_size must be within the PANTHER catalog")
    if not 0 <= minimum_sampling_rank < len(catalog):
        raise ValueError("minimum_sampling_rank must lie within the catalog")
    if fixed_split not in {None, "train", "validation", "test"}:
        raise ValueError("fixed_split must be train, validation, test, or None")
    old_digests: set[str] = set()
    pandit_digest_count = 0
    if pandit_path is not None or pandit_rows_path is not None:
        if pandit_path is None or pandit_rows_path is None:
            raise ValueError("Both PANDIT paths are required for overlap checking")
        old_digests = pandit_sequence_digests(pandit_path, pandit_rows_path)
        pandit_digest_count = len(old_digests)
    if reference_panther_dir is None:
        reference_dirs: list[Path] = []
    elif isinstance(reference_panther_dir, (str, Path)):
        reference_dirs = [Path(reference_panther_dir)]
    else:
        reference_dirs = [Path(value) for value in reference_panther_dir]
    for reference_dir in reference_dirs:
        old_digests.update(panther_sequence_digests(reference_dir))

    order = frozen_catalog_order(len(catalog), seed)
    accepted: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    attempted: set[str] = set()
    batch_size = max(20, workers * 5)
    cursor = minimum_sampling_rank
    while len(accepted) < sample_size and cursor < len(order):
        batch_indices = order[cursor : cursor + batch_size]
        cursor += len(batch_indices)
        records = catalog.iloc[batch_indices].to_dict("records")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _download_family_payloads,
                    record["family_id"],
                    raw_cache_dir,
                    api_base,
                ): record
                for record in records
            }
            for future in as_completed(futures):
                record = futures[future]
                family_id = record["family_id"]
                attempted.add(family_id)
                try:
                    tree_payload, msa_payload = future.result()
                except PantherUnavailableError as error:
                    failures.append({"FAM": family_id, "error": repr(error)})
                    continue
                except Exception as error:
                    raise RuntimeError(
                        "PANTHER network retrieval failed; rerun to resume "
                        f"without replacing sampled family {family_id}"
                    ) from error
                try:
                    family = parse_panther_family(
                        family_id,
                        record["family_name"],
                        tree_payload,
                        msa_payload,
                    )
                    family_path = family_dir / f"{family_id}.json.gz"
                    _write_json_gz(family_path, family)
                    accepted.append(_family_manifest_row(family, old_digests))
                except Exception as error:
                    failures.append({"FAM": family_id, "error": repr(error)})
        print(
            f"PANTHER sample: accepted={min(len(accepted), sample_size)}/"
            f"{sample_size}, attempted={len(attempted)}, failures={len(failures)}",
            flush=True,
        )
    if len(accepted) < sample_size:
        raise RuntimeError(f"Only {len(accepted)} valid families were available")

    # Completion order is nondeterministic; keep the first sample_size families
    # according to the precommitted random catalog permutation.
    rank = {catalog.iloc[index]["family_id"]: position for position, index in enumerate(order)}
    manifest = pd.DataFrame(accepted)
    manifest["sampling_rank"] = manifest["FAM"].map(rank)
    manifest = manifest.nsmallest(sample_size, "sampling_rank").sort_values("sampling_rank")
    chosen = set(manifest["FAM"])
    for path in family_dir.glob("*.json.gz"):
        if path.name.removesuffix(".json.gz") not in chosen:
            path.unlink()
    manifest.to_csv(output_dir / "family_manifest.csv", index=False)
    pd.DataFrame(failures, columns=["FAM", "error"]).to_csv(
        output_dir / "download_failures.csv", index=False
    )
    if fixed_split is None:
        split = stratified_family_split(manifest, seed=seed)
        split_description = (
            "family-grouped 60/20/20, stratified by log(1+family size)"
        )
    else:
        split = manifest[["FAM", "ANO"]].copy()
        split["split"] = fixed_split
        split["log_size_stratum"] = pd.cut(
            np.log1p(split["ANO"]), bins=10, duplicates="drop"
        ).astype(str)
        split = split.sort_values("FAM").reset_index(drop=True)
        split_description = f"all families assigned to {fixed_split}"
    split.to_csv(output_dir / "family_split.csv", index=False)
    protocol = {
        **source_metadata,
        "sample_size": sample_size,
        "sampling_seed": seed,
        "minimum_sampling_rank": minimum_sampling_rank,
        "sampling_frame": "uniform without replacement over PANTHER families",
        "replacement_rule": "next family in the frozen random permutation after a technical parsing failure",
        "size_filter": None,
        "tree_rooting": "as_is (official PANTHER reconciled root)",
        "msa_policy": "uppercase/dash tree-building columns; lower-case/dot columns masked",
        "split": split_description,
        "pandit_exact_sequence_hashes": pandit_digest_count,
        "reference_exact_sequence_hashes": len(old_digests),
        "reference_panther_dirs": [str(path) for path in reference_dirs],
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False, default=json_default)
    )
    return manifest.reset_index(drop=True)


def load_panther_family(family_dir: str | Path, family_id: str) -> dict[str, Any]:
    return _read_json_gz(Path(family_dir) / f"{family_id}.json.gz")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a reproducible PANTHER v19 family sample")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pandit-path", type=Path)
    parser.add_argument("--pandit-rows-path", type=Path)
    parser.add_argument("--reference-panther-dir", type=Path, action="append")
    parser.add_argument("--minimum-sampling-rank", type=int, default=0)
    parser.add_argument(
        "--fixed-split", choices=("train", "validation", "test")
    )
    parser.add_argument("--api-base", default=PANTHER_API_BASE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_panther_sample(
        output_dir=args.output_dir,
        sample_size=args.sample_size,
        seed=args.seed,
        workers=args.workers,
        pandit_path=args.pandit_path,
        pandit_rows_path=args.pandit_rows_path,
        reference_panther_dir=args.reference_panther_dir,
        minimum_sampling_rank=args.minimum_sampling_rank,
        fixed_split=args.fixed_split,
        api_base=args.api_base,
    )
    print(manifest["ANO"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))


if __name__ == "__main__":
    main()
