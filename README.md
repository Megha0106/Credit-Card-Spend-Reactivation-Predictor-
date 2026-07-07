# Credit Card Reactivation Predictor — Microservices ML System

**AIMLCZG546 — Assignment I, Objective 2**

Two architectural s:

1. **Microservices** — three independently deployable services, each with a single
   responsibility (Gateway :8000, Model Service :8001, Logging Service :8002).
2. **Pipe-and-Filter** — the Model Service runs the scoring flow internally as
   `validate_input -> extract_features -> run_model -> format_response`.

```
Client --> API Gateway (:8000, routing) --> Model Service (:8001, inference)
                                        --> Logging Service (:8002, observability)
```

## Layout

```
reactivation_microservices/
├── requirements.txt
├── data/BankChurners.csv
├── training/               
│   ├── eda.py                   #   exploratory data analysis
│   ├── tain.py                  #   train and produces model
│   └── BankChurners.csv         #   dataset for model training 
├── model_service/               # ML service (:8001)
│   ├── main.py                  #   POST /predict
│   ├── pipeline.py              #   Pipe-and-Filter (4 filters)
│   └── schemas.py               #   Pydantic validation
├── gateway/main.py              # non-ML service (:8000) routing/orchestration
├── logging_service/main.py      # non-ML service (:8002) observability
├── demo_pipeline.py             # standalone Pipe-and-Filter stage-by-stage demo
└── tests/test_services.py       # quality-attribute tests
```

## Setup

```bash
py -3.11 -m venv venv           
venv\Scripts\activate    
pip install -r requirements.txt
```

## 1. Data analysis and model training

```bash
python training/eda.py
python training/train.py     
```

## 2. Start the three services (three terminals)

```bash
uvicorn model_service.main:app   --port 8001      # Terminal 1
uvicorn logging_service.main:app --port 8002      # Terminal 2
uvicorn gateway.main:app         --port 8000      # Terminal 3
```

## 3. Call the system (client only talks to the gateway)

Open http://127.0.0.1:8000/docs and POST to `/predict`:

```json
{
  "Customer_Age": 45, "Gender": "M", "Dependent_count": 3,
  "Education_Level": "Graduate", "Marital_Status": "Married",
  "Income_Category": "$60K - $80K", "Card_Category": "Blue",
  "Months_on_book": 39, "Total_Relationship_Count": 5,
  "Contacts_Count_12_mon": 3, "Credit_Limit": 12691.0,
  "Total_Revolving_Bal": 777, "Avg_Open_To_Buy": 11914.0,
  "Total_Amt_Chng_Q4_Q1": 1.335, "Total_Trans_Amt": 1144,
  "Total_Trans_Ct": 42, "Total_Ct_Chng_Q4_Q1": 1.625,
  "Avg_Utilization_Ratio": 0.061
}
```

Then check the logged history at http://127.0.0.1:8002/history — proving the gateway
orchestrated both the Model and Logging services.

## 4. Demonstrate the Pipe-and-Filter pipeline (stage by stage)

```bash
python demo_pipeline.py
```

Prints the output of each filter: `validate_input -> extract_features -> run_model -> format_response`.

## 5. Tests

```bash
pytest tests/ -v
```

## Screenshots for the report

1. Gateway `/docs` returning a prediction.
2. `http://127.0.0.1:8002/history` showing the logged record (orchestration proof).
3. A bad request (e.g. `Avg_Utilization_Ratio: 5`) rejected with 422 (validation / robustness).
4. `python demo_pipeline.py` output showing the four pipe-and-filter stages.
5. `pytest tests/ -v` all passing.
