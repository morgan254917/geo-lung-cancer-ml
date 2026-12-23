"""GEO download and label extraction.

Handles the label-parsing bugs found in the starter:
- 'non-tumor' was matching the tumour regex via the hyphen word boundary.
- Plurals ('tumors', 'cancers') were not matched.
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import GEOparse
import pandas as pd
import requests

logger = logging.getLogger(__name__)

NON_TUMOUR_RE = re.compile(
    r"\b(non[-\s]?tumou?rs?|non[-\s]?cancers?|normal|control|healthy|adjacent)\b",
    re.IGNORECASE,
)
TUMOUR_RE = re.compile(
    r"\b(tumou?rs?|adenocarcinomas?|carcinomas?|cancer|malignant)\b",
    re.IGNORECASE,
)


def _sample_text(sample: Any) -> str:
    metadata = sample.metadata or {}
    metadata_lower = {str(k).lower(): v for k, v in metadata.items()}
    parts = []
    for field in ("title", "source_name_ch1", "characteristics_ch1", "description"):
        val = metadata_lower.get(field, "")
        if isinstance(val, list):
            parts.extend(str(v) for v in val)
        elif val:
            parts.append(str(val))
    return " ".join(parts)


def infer_label_from_text(text: str) -> Optional[str]:
    """Return label from free text, checking non-tumour first.

    Priority order is deliberate. 'non-tumor lung tissue' contains both
    'non-tumor' and 'tumor' as substrings; checking non-tumour first
    avoids the false-positive on the tumour pattern.
    """
    if NON_TUMOUR_RE.search(text):
        return "non_tumour"
    if TUMOUR_RE.search(text):
        return "tumour"
    return None


def infer_label(sample: Any) -> Optional[str]:
    return infer_label_from_text(_sample_text(sample))


def _geo_soft_url(gse_id: str) -> str:
    prefix = re.sub(r"\d{1,3}$", "nnn", gse_id)
    if prefix == gse_id:
        prefix = "GSEnnn"
    return (
        f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse_id}/soft/"
        f"{gse_id}_family.soft.gz"
    )


def _download_geo_https(gse_id: str, raw_dir: Path) -> Path:
    """Download GEO family SOFT archive over HTTPS as a reliable fallback."""
    dest = raw_dir / f"{gse_id}_family.soft.gz"
    tmp = raw_dir / f"{gse_id}_family.soft.gz.part"
    url = _geo_soft_url(gse_id)
    logger.info("Downloading %s via HTTPS fallback: %s", gse_id, url)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)
    logger.info("Saved %s (%d bytes)", dest, dest.stat().st_size)
    return dest


def load_geo_series(gse_id: str, raw_dir: Path) -> Tuple[pd.DataFrame, pd.Series, Dict]:
    """Download GEO series, extract expression matrix and labels."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    soft_path = raw_dir / f"{gse_id}_family.soft.gz"
    logger.info("Downloading/reading %s from NCBI GEO", gse_id)

    if not soft_path.exists():
        try:
            soft_path = _download_geo_https(gse_id, raw_dir)
        except Exception as exc:
            logger.warning(
                "HTTPS download failed (%s); falling back to GEOparse.get_GEO.", exc
            )
            gse = GEOparse.get_GEO(gse_id, destdir=str(raw_dir), annotate_gpl=True)
            soft_path = None

    if soft_path is not None:
        gse = GEOparse.get_GEO(filepath=str(soft_path), silent=True)

    expression = gse.pivot_samples("VALUE")
    if not str(expression.index[0]).startswith("GSM"):
        if str(expression.columns[0]).startswith("GSM"):
            expression = expression.T
    expression = expression.apply(pd.to_numeric, errors="coerce")

    labels = {}
    unmapped = []
    for gsm_name, sample in gse.gsms.items():
        label = infer_label(sample)
        if label is None:
            unmapped.append(gsm_name)
        else:
            labels[gsm_name] = label

    if unmapped:
        logger.warning("%d samples could not be labelled (first 5: %s)",
                       len(unmapped), unmapped[:5])

    label_series = pd.Series(labels, name="label")
    common = expression.index.intersection(label_series.index)
    expression = expression.loc[common]
    label_series = label_series.loc[common]

    counts = label_series.value_counts()
    logger.info("Retained %d labelled samples: %s", len(label_series), counts.to_dict())

    if label_series.nunique() < 2 or label_series.value_counts().min() < 5:
        raise RuntimeError(
            "Label extraction failed. Counts: %s. "
            "Unmapped sample IDs (first 10): %s. "
            "Inspect the GEO metadata and update infer_label()."
            % (counts.to_dict(), unmapped[:10])
        )

    return expression, label_series, {"gse": gse, "unmapped": unmapped}


def extract_probe_to_gene(gse) -> Dict[str, str]:
    """Extract probe to gene symbol mapping from GPL annotation if available."""
    mapping: Dict[str, str] = {}
    if not hasattr(gse, "gpls") or not gse.gpls:
        return mapping
    for gpl_id, gpl in gse.gpls.items():
        try:
            table = gpl.table
            if table is None or table.empty:
                continue
            id_col = None
            gene_col = None
            for col in table.columns:
                col_lower = str(col).lower()
                if col_lower in ("id", "probe_id", "id_ref"):
                    id_col = col
                if "gene symbol" in col_lower or col_lower == "symbol":
                    gene_col = col
            if id_col is None or gene_col is None:
                continue
            for _, row in table.iterrows():
                pid = row[id_col]
                gene = row[gene_col]
                if pid and gene and not pd.isna(gene):
                    gene_str = str(gene).split("///")[0].strip()
                    mapping[str(pid)] = gene_str
            logger.info("Extracted %d probe to gene mappings from %s",
                        len(mapping), gpl_id)
        except Exception as exc:
            logger.warning("Could not extract mapping from %s: %s", gpl_id, exc)
    return mapping
