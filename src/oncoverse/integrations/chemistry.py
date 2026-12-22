"""Lazy RDKit adapters for molecular parsing and featurization."""

from __future__ import annotations

import operator
from typing import Any

from .lazy import import_api, require


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        normalized = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if normalized < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(normalized)


def smiles_to_mol(smiles: str, *, sanitize: bool = True):
    """Parse a SMILES string and reject invalid or empty molecules."""
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("smiles must be a non-empty string")
    if not isinstance(sanitize, bool):
        raise ValueError("sanitize must be a boolean")
    chem = import_api("rdkit", "Chem")
    molecule = chem.MolFromSmiles(smiles, sanitize=sanitize)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return molecule


def _molecule(smiles_or_mol):
    if isinstance(smiles_or_mol, str):
        return smiles_to_mol(smiles_or_mol)
    if smiles_or_mol is None or not callable(getattr(smiles_or_mol, "GetNumAtoms", None)):
        raise ValueError("expected a SMILES string or RDKit molecule")
    return smiles_or_mol


def _molecules(values):
    if isinstance(values, str) or callable(getattr(values, "GetNumAtoms", None)):
        values = [values]
    else:
        try:
            values = list(values)
        except TypeError as exc:
            raise ValueError("expected a molecule or iterable of molecules") from exc
    if not values:
        raise ValueError("at least one molecule is required")
    return [_molecule(value) for value in values]


def molecular_descriptors(smiles_or_mol) -> dict[str, Any]:
    """Return deterministic RDKit descriptors with a legacy descList fallback."""
    molecule = _molecule(smiles_or_mol)
    try:
        calculate = import_api("rdkit", "Descriptors.CalcMolDescriptors")
    except AttributeError:
        descriptors = import_api("rdkit", "Descriptors")
        entries = getattr(descriptors, "_descList", None) or getattr(descriptors, "descList", None)
        if not entries:
            raise AttributeError("RDKit exposes neither CalcMolDescriptors nor a descriptor list")
        values = {name: function(molecule) for name, function in entries}
    else:
        values = calculate(molecule)
    if not values:
        raise ValueError("RDKit returned no molecular descriptors")
    return {name: values[name] for name in sorted(values)}


def morgan_fingerprints(
    smiles_or_mols,
    radius: int = 2,
    n_bits: int = 1024,
) -> list[Any]:
    """Return Morgan bit fingerprints, preferring rdFingerprintGenerator."""
    radius = _integer(radius, "radius", 0)
    n_bits = _integer(n_bits, "n_bits", 1)
    molecules = _molecules(smiles_or_mols)
    try:
        get_generator = import_api("rdkit", "Chem.rdFingerprintGenerator.GetMorganGenerator")
    except AttributeError:
        legacy = import_api("rdkit", "AllChem.GetMorganFingerprintAsBitVect")
        return [legacy(molecule, radius, nBits=n_bits) for molecule in molecules]
    generator = get_generator(radius=radius, fpSize=n_bits)
    return [generator.GetFingerprint(molecule) for molecule in molecules]


def fingerprint_similarity(fp1, fp2) -> float:
    """Return Tanimoto similarity for compatible RDKit fingerprints."""
    if fp1 is None or fp2 is None:
        raise ValueError("fingerprints must not be None")
    if hasattr(fp1, "GetNumBits") and hasattr(fp2, "GetNumBits") and fp1.GetNumBits() != fp2.GetNumBits():
        raise ValueError("fingerprints must use the same number of bits")
    similarity = import_api("rdkit", "DataStructs.TanimotoSimilarity")
    return float(similarity(fp1, fp2))


def molecular_feature_matrix(
    smiles_or_mols,
    *,
    include_fingerprint: bool = True,
    n_bits: int = 1024,
    radius: int = 2,
):
    """Return numeric descriptor columns followed by optional Morgan bit columns."""
    numpy = require("numpy")
    n_bits = _integer(n_bits, "n_bits", 1)
    radius = _integer(radius, "radius", 0)
    if not isinstance(include_fingerprint, bool):
        raise ValueError("include_fingerprint must be a boolean")
    molecules = _molecules(smiles_or_mols)
    rows = [molecular_descriptors(molecule) for molecule in molecules]
    names = sorted({name for row in rows for name in row})
    if not names:
        raise ValueError("RDKit returned no molecular descriptors")
    matrix = numpy.empty((len(molecules), len(names)), dtype=float)
    for row_index, row in enumerate(rows):
        for column_index, name in enumerate(names):
            try:
                value = float(row[name])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"descriptor {name!r} is not numeric") from exc
            if not numpy.isfinite(value):
                raise ValueError(f"descriptor {name!r} is not finite")
            matrix[row_index, column_index] = value
    if include_fingerprint:
        fingerprints = morgan_fingerprints(molecules, radius=radius, n_bits=n_bits)
        bits = numpy.zeros((len(molecules), n_bits), dtype=numpy.uint8)
        for row_index, fingerprint in enumerate(fingerprints):
            on_bits = fingerprint.GetOnBits()
            if any(bit < 0 or bit >= n_bits for bit in on_bits):
                raise ValueError("fingerprint contains a bit outside n_bits")
            bits[row_index, list(on_bits)] = 1
        matrix = numpy.concatenate((matrix, bits), axis=1)
    return matrix


__all__ = [
    "fingerprint_similarity", "molecular_descriptors", "molecular_feature_matrix",
    "morgan_fingerprints", "smiles_to_mol",
]
