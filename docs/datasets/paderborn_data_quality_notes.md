# Paderborn Dataset ? Data Quality Notes

## Dataset ingestion

- Total MAT recordings discovered: 2,560
- Successfully parsed recordings: 2,559
- Unreadable recordings: 1
- Number of bearing IDs: 32
- Number of operating conditions: 4
- Duplicate recording IDs: 0
- Missing metadata values: 0

## Unreadable recording

- Bearing: KA08
- Recording: N15_M01_F10_KA08_2.mat
- Error: TypeError ? Expecting matrix here
- Archive integrity: Verified using 7-Zip
- Extracted file hash: Matches the corresponding archive extraction
- Treatment: Preserved in the raw dataset and documented in the ingestion failure CSV. Excluded from parsed metadata.

## Variable-duration recordings

Two recordings from bearing KI16 exceed 4.05 seconds:

| Recording | Samples | Duration |
|---|---:|---:|
| N15_M01_F10_KI16_4 | 299,038 | 4.672454 s |
| N15_M07_F10_KI16_9 | 274,134 | 4.283333 s |

Both recordings have:
- Matching vibration and timestamp array lengths.
- Finite vibration values.
- Strictly increasing timestamps.
- Mean sampling rates close to 64 kHz.
- MATLAB measurement lengths matching the timestamp durations.
- No specified recording stop condition.

These recordings are retained without truncation. Original timestamps and signal lengths are preserved.

## Processing decisions

1. Preserve original raw recordings.
2. Do not force every recording to exactly four seconds.
3. Preserve original timestamps.
4. Use consistent fixed-length windows during feature extraction and model preparation, where appropriate.
5. Keep the unreadable recording documented rather than silently ignoring it.

## Important limitation

The cause of the single unreadable MATLAB recording has not been established. Its archive integrity and extracted-file hash were verified, but successful archive extraction does not establish that SciPy can decode its internal MATLAB structure.
