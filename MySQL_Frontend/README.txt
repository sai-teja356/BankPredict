BANKPREDICT MYSQL FRONTEND

This frontend is adapted from the supplied frontend (chandu).zip and wired to the
actual endpoints in BankPredict_MySQL_Backend/main.py.

FILES
- index.html
- style.css
- script.js

HOW TO RUN
1. Start MySQL Server.
2. Start the backend from the MySQL_Backend folder:
   uvicorn main:app --reload
3. Confirm http://127.0.0.1:8000/db-health returns status connected.
4. Open this frontend's index.html in Chrome, or use VS Code Live Server.

API CONNECTION
script.js uses http://127.0.0.1:8000 by default.
If your backend runs on another address, edit API_BASE_URL at the top of script.js.

IMPORTANT COMPATIBILITY NOTES
- Stakeholder Roles: switch between Campaign Analyst (bulk CSV upload, batch naming,
  record/batch deletion) and Call Center Agent (priority queue & call-status updates).
- Bulk prediction calls POST /predict-batch with { batch_name, customers }.
- Single customer prediction has been removed.
- History reads GET /batches and GET /predictions with pagination (plus Delete record/batch).
- Dashboard reads GET /, GET /db-health, and GET /predictions/summary for full MySQL totals.
- Contact Prioritization reads all positive predictions from GET /predictions, ranks them by
  probability, and lets Call Center Agents update call_status via PATCH /predictions/{id}.
- CSV must contain the 15 feature columns expected by the backend. The duration
  column may be present and is ignored. Do not include target column y.