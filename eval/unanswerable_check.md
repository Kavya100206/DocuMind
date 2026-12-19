# Unanswerable Query Absence Verification

Case-insensitive full-document substring search against `eval/corpus_pages.json` for all 16 unanswerable queries (10 original + 6 near-miss).
For near-miss queries, topic terms deliberately appear in the document while the asked-for specific answer terms have `0` hits (or unrelated hits shown verbatim).

## `rbi-una-01` (rbi_annual_report | `original`)
**Query:** What is the official rollout date for e₹-Retail in rural India announced in this report?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `e₹-r` | 17 | `gital Rupee DR - Disaster Recovery e₹-R - Digital Rupee - Retail DSIM - Department of Statisti` |
| `rural` | 71 | `t Centre Workshop CPI-RL - CPI for Rural Labourers DDs - Demand Drafts CPs - Commercial Papers ` |
| `rural india` | 0 | *(absent)* |
| `rollout date` | 0 | *(absent)* |
| `official rollout` | 0 | *(absent)* |

## `rbi-una-02` (rbi_annual_report | `original`)
**Query:** Who is the current Prime Minister of India?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `prime minister` | 5 | `r, the announcement sector such as Prime Minister Dhan-Dhaanya of the second Asset Monetisation Plan (20` |
| `modi` | 33 | `n 2024 on the back of softening commodity uncertainties, global financial market volatility pr` |
| `narendra` | 0 | *(absent)* |

## `rbi-una-03` (rbi_annual_report | `original`)
**Query:** What is the Bitcoin strategic reserve allocation held by the Reserve Bank of India?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `bitcoin` | 0 | *(absent)* |
| `crypto reserve` | 0 | *(absent)* |
| `strategic reserve` | 0 | *(absent)* |

## `rbi-una-04` (rbi_annual_report | `original`)
**Query:** What are the lyrics of the Indian national anthem?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `national anthem` | 0 | *(absent)* |
| `jana gana` | 0 | *(absent)* |
| `lyrics` | 0 | *(absent)* |

## `b28-una-01` (batch28_curriculum | `original`)
**Query:** What is the annual tuition fee and hostel cost for the Batch 28 program?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `tuition` | 0 | *(absent)* |
| `fee` | 0 | *(absent)* |
| `hostel` | 0 | *(absent)* |

## `b28-una-02` (batch28_curriculum | `original`)
**Query:** What is the average placement salary package for graduates of this curriculum?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `placement` | 0 | *(absent)* |
| `salary` | 0 | *(absent)* |
| `package` | 0 | *(absent)* |

## `orb-una-01` (orbitmind_proposal | `original`)
**Query:** What AWS monthly cloud budget is requested for deploying OrbitMind?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `aws` | 0 | *(absent)* |
| `budget` | 0 | *(absent)* |
| `monthly` | 0 | *(absent)* |
| `cost` | 0 | *(absent)* |

## `orb-una-02` (orbitmind_proposal | `original`)
**Query:** What F1 score and end-to-end latency did the trained recommender achieve on the test set?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `f1` | 0 | *(absent)* |
| `latency` | 0 | *(absent)* |
| `accuracy` | 1 | `ability of decision reasoning (not accuracy alone) 7. Assumptions & Limitations Assumptions ● TLE ` |
| `test set` | 0 | *(absent)* |

## `ano-una-01` (anomaly2_b | `original`)
**Query:** How should you tune the eps and min_samples parameters for DBSCAN according to these slides?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `dbscan` | 0 | *(absent)* |
| `eps` | 0 | *(absent)* |
| `min_samples` | 0 | *(absent)* |

## `ano-una-02` (anomaly2_b | `original`)
**Query:** What Python scikit-learn import and autoencoder architecture are shown in the lecture?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `python` | 0 | *(absent)* |
| `scikit` | 0 | *(absent)* |
| `sklearn` | 0 | *(absent)* |
| `autoencoder` | 0 | *(absent)* |

## `rbi-nm-01` (rbi_annual_report | `near_miss`)
**Query:** What prize money was awarded to the winners of the HaRBInger 2023 global hackathon?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `harbinger 2023` | 2 | `14, 2023 Second global hackathon - HaRBInger 2023 - with the theme ‘Inclusive Digital Services’ was laun` |
| `winner` | 2 | `e Bank has constituted an external winners based on several parameters, including committee in D` |
| `prize` | 0 | *(absent)* |
| `prize money` | 0 | *(absent)* |
| `cash award` | 0 | *(absent)* |

## `rbi-nm-02` (rbi_annual_report | `near_miss`)
**Query:** What annual interest rate does the Reserve Bank pay to holders of retail CBDC (e₹-R)?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `cbdc` | 40 | `Accounts Section Management System CBDC - Central Bank Digital Currency CIN - Corporate Identi` |
| `e₹-r` | 17 | `gital Rupee DR - Disaster Recovery e₹-R - Digital Rupee - Retail DSIM - Department of Statisti` |
| `interest rate` | 59 | `ng LPA - Long Period Average IRD - Interest Rate Derivatives LPG Liquefied Petroleum Gas IRF - Inter-Re` |
| `interest rate on cbdc` | 0 | *(absent)* |
| `holders of retail` | 0 | *(absent)* |

## `rbi-nm-03` (rbi_annual_report | `near_miss`)
**Query:** What is the monthly salary and retirement age of Governor Sanjay Malhotra?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `sanjay malhotra` | 12 | `TRAL BOARD / LOCAL BOARDS GOVERNOR Sanjay Malhotra DEPUTY GOVERNORS MEMBERS OF LOCAL BOARDS M. Rajeshwar ` |
| `governor` | 42 | `[p.7] CENTRAL BOARD / LOCAL BOARDS GOVERNOR Sanjay Malhotra DEPUTY GOVERNORS MEMBERS OF LOCAL BOAR` |
| `salary` | 0 | *(absent)* |
| `retirement age` | 0 | *(absent)* |
| `remuneration` | 7 | `aling System- NRC - Nomination and Remuneration Order Matching Committee xiii [p.22] SELECT ABBREVIATI` |

## `b28-nm-01` (batch28_curriculum | `near_miss`)
**Query:** What minimum CGPA and attendance percentage are required to enroll in Year 2 electives?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `electives` | 9 | `ndustry Immersion 12 Title Credits Electives 20 ICP 4 I PDC* 6 Web Dev 101 3 Total 168 Discrete Mat` |
| `prerequisites` | 2 | `i so ,n ps r. ovided the necessary prerequisites have been met. Title Credits III DSA IV 4 Capstone Pro` |
| `cgpa` | 0 | *(absent)* |
| `gpa` | 0 | *(absent)* |
| `attendance` | 0 | *(absent)* |

## `orb-nm-01` (orbitmind_proposal | `near_miss`)
**Query:** What exact numerical weights and OpenWeatherMap API rate limit are configured for OrbitMind's scoring model?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `weights` | 2 | `ng factor for optical satellites ● Weights assigned reflect realistic operational priorities Limi` |
| `static weights` | 1 | `ed ● Simplified weather modeling ● Static weights (future versions may learn them dynamically) 8. Projec` |
| `openweathermap` | 4 | `atellite Catalog) Yes Weather Data OpenWeatherMap API Yes Satellite Metadata Public satellite specificat` |
| `rate limit` | 0 | *(absent)* |
| `api key` | 0 | *(absent)* |
| `pricing` | 0 | *(absent)* |

## `ano-nm-01` (anomaly2_b | `near_miss`)
**Query:** Which distance metric (Euclidean or Manhattan) and sample size per tree are used by Isolation Forest and LOF in these slides?

| Term | Count | Sample Context (if present) |
|---|---:|---|
| `isolation` | 1 | `[p.1] FOREST ISOLATION l D dataset Finance series columns Age Salary FOR 20 1` |
| `forest` | 2 | `[p.1] FOREST ISOLATION l D dataset Finance series columns Age Salar` |
| `lof` | 6 | `on 0.05 5 outliers outliers 0.1 10 LOF local Outlier Factor is based on k nn Density [p.4] f ` |
| `trees` | 3 | `o to age FOREST Combination Random Trees of Random splits Main Idea Tries to isolate apoint by ` |
| `euclidean` | 0 | *(absent)* |
| `manhattan` | 0 | *(absent)* |
| `distance metric` | 0 | *(absent)* |
| `sample size` | 0 | *(absent)* |
| `256` | 0 | *(absent)* |
