# Data

`nyc_ems_incidents_2024_2025.csv.gz` (817,247 incidents, January 1, 2024 to August 31, 2025) is an extract of the
**EMS Incident Dispatch Data** of NYC Open Data (dataset `76xm-jjuj`, https://data.cityofnewyork.us/d/76xm-jjuj),
published by the City of New York under the NYC Open Data Terms of Use. It was retrieved through the Socrata API in 2025 with the filter

```
INCIDENT_DATETIME >= '2024-01-01T00:00:00.000'
AND INCIDENT_TRAVEL_TM_SECONDS_QY IS NOT NULL
AND VALID_INCIDENT_RSPNS_TIME_INDC = 'Y'
```

and, when it was retrieved, it contained the incidents until August 31, 2025. Only the columns used by the code are kept, in the original order of the rows
(the row order defines the indices of the demand points and of the conflict edges):

| Column | Use |
|---|---|
| `CAD_INCIDENT_ID` | incident identifier |
| `INCIDENT_DATETIME` | creation time, defines the observation windows |
| `INITIAL_CALL_TYPE` | regime (`CARDBR`, `INJURY`, `SICK`, `UNC`) |
| `INITIAL_SEVERITY_LEVEL_CODE` | severity |
| `BOROUGH`, `INCIDENT_DISPATCH_AREA`, `ZIPCODE` | location: borough instances, conflict edges, ZIP codes of the held-out test |
| `INCIDENT_TRAVEL_TM_SECONDS_QY` | travel time $t_a$ |
| `TOTAL_INCIDENT_TIME_SECONDS` | total duration, threshold $t^\star_a$ |
| `FIRST_ASSIGNMENT_DATETIME`, `INCIDENT_CLOSE_DATETIME`, `DISPATCH_RESPONSE_SECONDS_QY` | busy and waiting times of the held-out test |

The benchmark and the case study use the incidents of 2025 (until August 31). The held-out test designs with 2024 and evaluates on January–August 2025.
