# Local manifest schema

Each row represents one original image file, including exclusions. Blank cells mean unavailable information. Identifiers and paths are private.

| Column | Meaning |
|---|---|
| dataset_source, image_id, image_path, format | Local collection, original filename stem, relative path and extension |
| duplicate_group, phash | Byte SHA-256 and a perceptual hash from 63 low-frequency DCT coefficients |
| width, height | Decoded dimensions in pixels |
| blur, brightness, contrast | Laplacian variance, mean gray level and gray standard deviation on a 224-pixel square |
| dark, light | Fractions below 6 and above 249 in grayscale |
| warnings, image_quality_score, quality | Flags, one minus 0.25 per flag floored at zero, and Acceptable / Moderate / Poor or Corrupt |
| split | train, validation, test or excluded |
| patient_id, lesion_id | Available source identifiers used to check grouping |
| diagnostic, original_diagnosis, standardized_diagnosis, reference | PAD diagnosis, source label, task code and available ISIC reference code |
| malignancy_label | Operational 1 for BCC, SCC, MEL or malignant and 0 for NEV, BKL, DF, SEK or benign. Other diagnoses remain blank. Only the compatible four-code subset enters cross-source binary training. |
| age, sex, anatomical_site, skin_type | Source age in years (approximate in ISIC), recorded sex, location and recorded Fitzpatrick category |
| diameter_1, diameter_2 | PAD lesion dimensions in source units |
| skin_cancer_history, cancer_history, clinical_history | Recorded history flags and their pipe-delimited summary |
| itch, grew, hurt, changed, bleed, elevation, lesion_characteristics | Recorded signs and their ordered summary, with ? for unknown |
| metadata_source, metadata_available | Exact table match and whether at least one model field is present |
| missing_feature_mask | m then one bit per field, 1 for missing. Order is age, both diameters, sex, site, skin type, both histories, itch, grew, hurt, changed, bleed, elevation. |

The model only consumes fields listed in src/dataset.py as FIELDS plus image quality where applicable. Source labels, IDs, biopsy status and grouping hashes never enter the MLP.
