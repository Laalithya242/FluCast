# FluCast Data Quality & Validation Report

- **Overall Status**: PASSED (Valid)
- **Total Records**: 8,393
- **Total Columns**: 16

## 1. Schema Validation
- Status: OK
- Missing Critical Columns: None

## 2. Geographical Coverage
- All 11 Target Surveillance Regions Present: True
- Regions Found (11): hhs1, hhs10, hhs2, hhs3, hhs4, hhs5, hhs6, hhs7, hhs8, hhs9, nat

## 3. Duplicate Analysis
- Duplicate (Region, Epiweek) Pairs: 0

## 4. Value Validity & Boundary Checks
- Boundary Violations: 0
  - All % WEIGHTED ILI values within [0, 100]%, non-negative counts, valid MMWR weeks.

## 5. Missing Values Audit
- Primary Target (% WEIGHTED ILI) Missing Count: 0

| Column | Null Count | Null % |
| :--- | :--- | :--- |
| `release_date` | 0 | 0.0% |
| `region` | 0 | 0.0% |
| `issue` | 0 | 0.0% |
| `epiweek` | 0 | 0.0% |
| `lag` | 0 | 0.0% |
| `num_ili` | 0 | 0.0% |
| `num_patients` | 0 | 0.0% |
| `num_providers` | 0 | 0.0% |
| `num_age_0` | 0 | 0.0% |
| `num_age_1` | 0 | 0.0% |
| `num_age_2` | 8,393 | 100.0% |
| `num_age_3` | 0 | 0.0% |
| `num_age_4` | 0 | 0.0% |
| `num_age_5` | 0 | 0.0% |
| `wili` | 0 | 0.0% |
| `ili` | 0 | 0.0% |

## 6. Temporal Continuity
- Continuous Sequence (Zero Gaps): True
- Total Sequence Gaps Across All Regions: 0