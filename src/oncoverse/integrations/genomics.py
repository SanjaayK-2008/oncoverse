"""Lazy, local adapters for genomics and single-cell workflows."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import inspect
from itertools import islice
import math
import operator
from pathlib import Path
from typing import Any

from .conversion import to_numpy
from .lazy import import_api, require


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        normalized = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if normalized < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(normalized)


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return normalized


def _sequence(sequence: Any):
    seq_type = import_api("biopython", "Seq")
    try:
        seq = seq_type(sequence)
    except (TypeError, ValueError) as exc:
        raise ValueError("sequence must be a non-empty biological sequence") from exc
    if not len(seq):
        raise ValueError("sequence must not be empty")
    return seq


def parse_fasta(path_or_handle) -> list[Any]:
    """Read FASTA records from a local path or caller-owned handle."""
    seqio = import_api("biopython", "SeqIO")
    return list(seqio.parse(path_or_handle, "fasta"))


def sequence_statistics(sequence) -> dict[str, Any]:
    """Return sequence length, GC fractions, and uppercase residue counts."""
    text = str(_sequence(sequence)).upper()
    gc_fraction = (text.count("G") + text.count("C")) / len(text)
    return {
        "length": len(text),
        "gc_fraction": gc_fraction,
        "gc_percent": 100.0 * gc_fraction,
        "base_counts": dict(sorted(Counter(text).items())),
    }


def reverse_complement(sequence) -> str:
    """Return the reverse complement as plain text."""
    return str(_sequence(sequence).reverse_complement())


def translate(sequence, table: str = "Standard") -> str:
    """Translate a complete nucleotide sequence with a Biopython codon table."""
    seq = _sequence(sequence)
    if len(seq) % 3:
        raise ValueError("sequence length must be a multiple of three")
    return str(seq.translate(table=table))


def read_h5ad(path, **kwargs):
    """Read an AnnData object from an H5AD file."""
    return import_api("anndata", "read_h5ad")(path, **kwargs)


def write_h5ad(adata, path, **kwargs) -> None:
    """Write an AnnData object to an H5AD file."""
    import_api("anndata", "write_h5ad")(adata, path, **kwargs)


def create_anndata(counts, metadata=None, *, var=None, **kwargs):
    """Construct AnnData from a cells-by-genes matrix and cell metadata."""
    anndata = require("anndata")
    numpy = require("numpy")
    values = to_numpy(counts)
    if values.ndim != 2 or not values.size:
        raise ValueError("counts must be a non-empty two-dimensional matrix")
    if values.dtype.kind not in "biuf" or not numpy.isfinite(values).all() or (values < 0).any():
        raise ValueError("counts must contain finite, non-negative numeric values")
    obs = metadata
    if metadata is not None:
        pandas = require("pandas")
        if not isinstance(metadata, pandas.DataFrame):
            metadata = pandas.DataFrame(metadata)
        if len(metadata) != values.shape[0]:
            raise ValueError("metadata rows must align with counts cell rows")
        if not metadata.index.is_unique:
            raise ValueError("metadata cell index must be unique")
        obs = metadata.copy()
        if isinstance(counts, pandas.DataFrame):
            if not counts.index.is_unique or set(counts.index) != set(metadata.index):
                raise ValueError("counts cell index must align exactly with metadata")
            obs = metadata.loc[list(counts.index)].copy()
    matrix = counts if hasattr(counts, "iloc") and hasattr(counts, "columns") else values
    return anndata.AnnData(X=matrix, obs=obs, var=var, **kwargs)


def qc_and_cluster(
    adata,
    *,
    min_genes: int = 10,
    min_cells: int = 3,
    target_sum: float = 1e4,
    n_top_genes: int = 50,
    n_comps: int = 10,
    n_neighbors: int = 10,
    run_umap: bool = True,
    groupby: str | list[str] | None = None,
    method: str = "wilcoxon",
    **kwargs,
):
    """Copy AnnData, run Scanpy QC/embedding, and optionally rank marker genes."""
    scanpy = require("scanpy")
    if not hasattr(adata, "copy") or not hasattr(adata, "X"):
        raise ValueError("adata must be an AnnData-like object with X and copy()")
    min_genes = _integer(min_genes, "min_genes")
    min_cells = _integer(min_cells, "min_cells")
    target_sum = _positive_number(target_sum, "target_sum")
    n_top_genes = _integer(n_top_genes, "n_top_genes", 1)
    n_comps = _integer(n_comps, "n_comps", 1)
    n_neighbors = _integer(n_neighbors, "n_neighbors", 1)
    if not isinstance(run_umap, bool):
        raise ValueError("run_umap must be a boolean")
    groups = [groupby] if isinstance(groupby, str) else groupby
    if groups is not None and (not groups or any(not isinstance(group, str) or not group for group in groups)):
        raise ValueError("groupby must contain non-empty adata.obs column names")
    if kwargs and groups is None:
        raise ValueError("extra keyword arguments require groupby for rank_genes_groups")

    result = adata.copy()
    scanpy.pp.filter_cells(result, min_genes=min_genes)
    scanpy.pp.filter_genes(result, min_cells=min_cells)
    scanpy.pp.normalize_total(result, target_sum=target_sum)
    scanpy.pp.log1p(result)
    scanpy.pp.highly_variable_genes(result, n_top_genes=n_top_genes)
    scanpy.tl.pca(result, n_comps=n_comps)
    scanpy.tl.neighbors(result, n_neighbors=n_neighbors)
    if run_umap:
        scanpy.tl.umap(result)
    if groups is not None:
        columns = getattr(getattr(result, "obs", None), "columns", ())
        if any(group not in columns for group in groups):
            raise ValueError("every groupby column must exist in adata.obs")
        scanpy.tl.rank_genes_groups(result, groupby=groupby, method=method, **kwargs)
    return result


def run_differential_expression(
    counts,
    metadata,
    design_factor: str = "condition",
    reference=None,
    n_cpus: int = 1,
    **kwargs,
):
    """Fit PyDESeq2 on genes-by-samples counts and return differential-expression results."""
    deseq_class = import_api("pydeseq2", "DeseqDataSet")
    numpy = require("numpy")
    pandas = require("pandas")
    n_cpus = _integer(n_cpus, "n_cpus", 1)
    if not isinstance(design_factor, str) or not design_factor:
        raise ValueError("design_factor must be a non-empty metadata column name")
    if not isinstance(metadata, pandas.DataFrame):
        metadata = pandas.DataFrame(metadata)
    if design_factor not in metadata.columns:
        raise ValueError(f"design_factor {design_factor!r} is absent from metadata")
    if not metadata.index.is_unique:
        raise ValueError("metadata sample index must be unique")

    values = to_numpy(counts)
    if values.ndim != 2 or not values.size:
        raise ValueError("counts must be a non-empty genes-by-samples matrix")
    if values.dtype.kind not in "biuf" or not numpy.isfinite(values).all() or (values < 0).any():
        raise ValueError("counts must contain finite, non-negative numeric values")
    if (values != numpy.floor(values)).any():
        raise ValueError("counts must contain integer values")
    if isinstance(counts, pandas.DataFrame):
        if not counts.columns.is_unique or not counts.index.is_unique:
            raise ValueError("counts gene and sample labels must be unique")
        samples = list(counts.columns)
        if len(samples) != len(metadata) or set(samples) != set(metadata.index):
            raise ValueError("counts sample columns must align exactly with metadata rows")
        metadata = metadata.loc[samples].copy()
    elif len(metadata) != values.shape[1]:
        raise ValueError("metadata rows must align with counts sample columns")
    if reference is not None and reference not in set(metadata[design_factor].dropna()):
        raise ValueError("reference level is absent from the design factor")

    try:
        parameters = inspect.signature(deseq_class).parameters
    except (TypeError, ValueError) as exc:
        raise RuntimeError("cannot inspect the PyDESeq2 DeseqDataSet constructor") from exc
    options = dict(kwargs)
    options["design_factors"] = design_factor
    if reference is not None:
        options["ref_level"] = reference
    if "n_cpus" in parameters and "n_cpus" not in options:
        options["n_cpus"] = n_cpus
    if "adata" in parameters:
        gene_index = counts.index if isinstance(counts, pandas.DataFrame) else None
        var = pandas.DataFrame(index=gene_index) if gene_index is not None else None
        options["adata"] = create_anndata(values.T, metadata, var=var)
    elif "counts" in parameters:
        options["counts"] = counts.copy() if isinstance(counts, pandas.DataFrame) else values
        options["metadata"] = metadata
    else:
        raise RuntimeError("PyDESeq2 exposes neither an adata= nor a counts= constructor")

    dataset = deseq_class(**options)
    dataset.deseq2()
    results = getattr(dataset, "results_df", None)
    if results is None:
        to_dataframe = getattr(dataset, "to_dataframe", None)
        if not callable(to_dataframe):
            raise RuntimeError("PyDESeq2 exposes neither results_df nor to_dataframe()")
        results = to_dataframe()
    if results is None:
        raise RuntimeError("PyDESeq2 returned no differential-expression results")
    return results.copy() if hasattr(results, "copy") else results


def _local_gene_sets(gene_sets):
    if isinstance(gene_sets, Mapping):
        if not gene_sets:
            raise ValueError("gene_sets must not be empty")
        local = {}
        for name, genes in gene_sets.items():
            genes = [genes] if isinstance(genes, str) else list(genes)
            if not isinstance(name, str) or not name or not genes or any(not isinstance(gene, str) or not gene for gene in genes):
                raise ValueError("each gene set needs a name and non-empty gene identifiers")
            local[name] = genes
        return local
    candidates = [gene_sets] if isinstance(gene_sets, (str, Path)) else list(gene_sets)
    if not candidates:
        raise ValueError("gene_sets must contain a local GMT file or mapping")
    paths = []
    for candidate in candidates:
        path = Path(candidate)
        if not path.is_file():
            raise ValueError("gene_sets must be local files or mappings; remote libraries are disabled")
        paths.append(str(path))
    return paths[0] if isinstance(gene_sets, (str, Path)) else paths


def _results_table(result):
    results = getattr(result, "results", None)
    if results is None:
        raise RuntimeError("GSEApy completed without exposing a results table")
    return results


def prerank_gene_sets(ranking, gene_sets, *, outdir=None, **kwargs):
    """Run GSEApy preranked enrichment against local gene sets."""
    gseapy = require("gseapy")
    pandas = require("pandas")
    numpy = require("numpy")
    local_gene_sets = _local_gene_sets(gene_sets)
    if isinstance(ranking, pandas.DataFrame):
        if ranking.shape[1] != 2:
            raise ValueError("ranking must have gene and score columns")
        genes = ranking.iloc[:, 0]
        scores = to_numpy(ranking.iloc[:, 1])
    else:
        if isinstance(ranking, Mapping):
            ranking = pandas.Series(ranking)
        if not isinstance(ranking, pandas.Series):
            raise ValueError("ranking must be a mapping, Series, or two-column DataFrame")
        genes = ranking.index.to_series()
        scores = to_numpy(ranking)
    if genes.empty or genes.isna().any() or not genes.is_unique or any(not isinstance(gene, str) or not gene for gene in genes):
        raise ValueError("ranking gene identifiers must be unique, non-missing strings")
    if scores.dtype.kind not in "biuf" or not numpy.isfinite(scores).all():
        raise ValueError("ranking scores must be finite numbers")
    return _results_table(gseapy.prerank(rnk=ranking, gene_sets=local_gene_sets, outdir=outdir, **kwargs))


def enrich_gene_sets(gene_list, gene_sets, *, outdir=None, **kwargs):
    """Run GSEApy over-representation enrichment against local gene sets."""
    gseapy = require("gseapy")
    local_gene_sets = _local_gene_sets(gene_sets)
    genes = [gene_list] if isinstance(gene_list, str) else list(gene_list)
    if not genes or any(not isinstance(gene, str) or not gene for gene in genes):
        raise ValueError("gene_list must contain non-empty gene identifiers")
    genes = list(dict.fromkeys(genes))
    return _results_table(gseapy.enrich(gene_list=genes, gene_sets=local_gene_sets, outdir=outdir, **kwargs))


def read_vcf_records(path, *, max_records: int | None = None) -> list[Any]:
    """Read local VCF records, optionally stopping after max_records."""
    if max_records is not None:
        max_records = _integer(max_records, "max_records")
    variant_file = import_api("pysam", "VariantFile")
    with variant_file(str(path), "r") as handle:
        return list(islice(handle, max_records)) if max_records is not None else list(handle)


def fetch_fasta_sequence(path, contig: str, start: int, end: int) -> str:
    """Fetch a 0-based, end-exclusive interval from an indexed local FASTA."""
    if not isinstance(contig, str) or not contig:
        raise ValueError("contig must be a non-empty name")
    start = _integer(start, "start")
    end = _integer(end, "end")
    if start >= end:
        raise ValueError("start must be smaller than end")
    fasta_file = import_api("pysam", "FastaFile")
    with fasta_file(str(path)) as handle:
        if contig not in handle.references:
            raise ValueError(f"contig {contig!r} is absent from the FASTA")
        if end > handle.get_reference_length(contig):
            raise ValueError("end exceeds the contig length")
        return handle.fetch(contig, start, end)


def _count_matrix(counts):
    numpy = require("numpy")
    matrix = to_numpy(counts)
    if matrix.ndim != 2 or not matrix.size:
        raise ValueError("counts must be a non-empty samples-by-taxa matrix")
    if matrix.dtype.kind not in "biuf" or not numpy.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("counts must contain finite, non-negative numeric values")
    return matrix


def alpha_diversity(counts, metric: str = "shannon", *, taxa=None, **kwargs):
    """Calculate per-sample scikit-bio alpha diversity."""
    if not isinstance(metric, str) or not metric:
        raise ValueError("metric must be a non-empty scikit-bio metric name")
    function = import_api("scikit-bio", "diversity.alpha_diversity")
    return function(metric, _count_matrix(counts), taxa=taxa, **kwargs)


def beta_diversity(counts, metric: str = "braycurtis", **kwargs):
    """Calculate a scikit-bio pairwise beta-diversity DistanceMatrix."""
    if not isinstance(metric, str) or not metric:
        raise ValueError("metric must be a non-empty scikit-bio metric name")
    function = import_api("scikit-bio", "diversity.beta_diversity")
    return function(metric, _count_matrix(counts), **kwargs)


def permanova(distance_matrix, grouping, *, permutations: int = 999, **kwargs):
    """Run scikit-bio PERMANOVA with sample-aligned grouping labels."""
    numpy = require("numpy")
    function = import_api("scikit-bio", "stats.distance.permanova")
    permutations = _integer(permutations, "permutations", 1)
    matrix_ids = getattr(distance_matrix, "ids", None)
    if matrix_ids is not None and hasattr(grouping, "index"):
        if len(grouping) != len(matrix_ids) or set(grouping.index) != set(matrix_ids):
            raise ValueError("grouping labels must align with distance-matrix sample IDs")
        grouping = grouping.loc[list(matrix_ids)]
    elif matrix_ids is not None and isinstance(grouping, Mapping):
        if set(grouping) != set(matrix_ids):
            raise ValueError("grouping labels must align with distance-matrix sample IDs")
        grouping = [grouping[sample] for sample in matrix_ids]
    labels = numpy.asarray(grouping)
    if labels.ndim != 1 or not labels.size:
        raise ValueError("grouping must be a non-empty one-dimensional sample vector")
    values = to_numpy(getattr(distance_matrix, "data", distance_matrix))
    if values.ndim != 2 or values.shape[0] != values.shape[1] or values.shape[0] != len(labels):
        raise ValueError("distance_matrix must be square and align with grouping rows")
    if values.dtype.kind not in "biuf" or not numpy.isfinite(values).all():
        raise ValueError("distance_matrix must contain finite numeric distances")
    if (values < 0).any() or not numpy.allclose(values, values.T) or not numpy.allclose(numpy.diag(values), 0):
        raise ValueError("distance_matrix must be symmetric, non-negative, and have a zero diagonal")
    if not hasattr(distance_matrix, "data"):
        distance_matrix = import_api("scikit-bio", "DistanceMatrix")(values)
    return function(distance_matrix, labels, permutations=permutations, **kwargs)


__all__ = [
    "alpha_diversity", "beta_diversity", "create_anndata", "enrich_gene_sets",
    "fetch_fasta_sequence", "parse_fasta", "permanova", "prerank_gene_sets",
    "qc_and_cluster", "read_h5ad", "read_vcf_records", "reverse_complement",
    "run_differential_expression", "sequence_statistics", "translate", "write_h5ad",
]
