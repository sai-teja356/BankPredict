BANKPREDICT BACKEND - MYSQL SETUP
=================================

WHAT CHANGED
------------
- Kept the existing trained model file and feature inputs unchanged.
- Kept POST /predict-batch (bulk prediction only; single prediction removed).
- Normalized MySQL schema into prediction_batches (parent) and prediction_history (child)
  linked by FOREIGN KEY (batch_id) ON DELETE CASCADE, plus a call_status column.
- Added full CRUD endpoints:
  - Create: POST /predict-batch (supports batch_name and JSON array or object payload)
  - Read:   GET /batches, GET /predictions (pagination/all/filters), GET /predictions/summary
  - Update: PATCH /predictions/{id} (updates call_status)
  - Delete: DELETE /predictions/{id}, DELETE /batches/{batch_id}
- Added GET /db-health to test the database connection.
- On startup, existing prediction_history tables are safely migrated without data loss.
- No MongoDB dependency is used.

STEP 1: PLACE THE BACKEND
-------------------------
Extract this folder. It should contain:
  main.py
  requirements.txt
  schema.sql
  .env.example
  models/best_model.pkl

STEP 2: CREATE THE MYSQL DATABASE
---------------------------------
1. Start your MySQL Server.
2. Open MySQL Workbench and connect to your local MySQL instance.
3. Open schema.sql from this folder.
4. Execute the complete script (lightning icon).

It creates the bankpredict_db database and prediction_history table.
The backend also checks/creates the table when it starts.

STEP 3: CONFIGURE YOUR MYSQL LOGIN
----------------------------------
1. In the Backend folder, make a copy of .env.example.
2. Rename the copy to .env (exactly .env, not .env.txt).
3. Set MYSQL_USER and MYSQL_PASSWORD to your MySQL username/password.
4. Usually MYSQL_HOST=localhost and MYSQL_PORT=3306 for local MySQL.
5. Keep MYSQL_DATABASE=bankpredict_db unless you changed the database name.

Example for a local root account with a password:
  MYSQL_HOST=localhost
  MYSQL_PORT=3306
  MYSQL_USER=root
  MYSQL_PASSWORD=your_actual_password
  MYSQL_DATABASE=bankpredict_db

Do not share your real .env file or commit it to Git.

STEP 4: INSTALL PYTHON PACKAGES
-------------------------------
Open a terminal in this Backend folder and run:

  python -m venv venv
  venv\Scripts\activate
  pip install -r requirements.txt

If you already have a working virtual environment, activate it and run:
  pip install -r requirements.txt

STEP 5: START THE BACKEND
-------------------------
Run this from the Backend folder:

  uvicorn main:app --reload

Expected startup message includes:
  MySQL connected. prediction_history table is ready.

Open API documentation:
  http://127.0.0.1:8000/docs

STEP 6: TEST MYSQL STORAGE
--------------------------
1. Open GET /db-health. Expected: {"database":"MySQL","status":"connected"}
2. Send customers to POST /predict-batch using the existing 15 input fields.
3. The response should show saved_to_database=true and saved_records equal to
   the number of customers sent. Each row from that batch has the same batch_id.
4. Open GET /predictions and GET /predictions/summary. The new rows should appear.

You can also verify directly in MySQL Workbench:
  USE bankpredict_db;
  SELECT * FROM prediction_history ORDER BY id DESC;

ENDPOINT SUMMARY
----------------
GET    /                    API status
GET    /db-health           MySQL connection check
POST   /predict-batch       Create batch + predict customers in bulk and save to MySQL
GET    /batches             List saved prediction batches with summary counts
GET    /predictions         View saved prediction history (limit/offset/all/filters)
GET    /predictions/summary View total/yes/no/high-priority/call-status/batch counts
PATCH  /predictions/{id}    Update call_status (Pending/Contacted/Converted/Not Interested)
DELETE /predictions/{id}    Delete a single prediction record
DELETE /batches/{batch_id}  Delete a batch and cascade-delete its predictions
GET    /docs                Interactive API documentation

IMPORTANT
---------
The API now requires MySQL to be available at backend startup. If startup fails,
check that MySQL Server is running, the database was created, and .env values
are correct. A prediction is only reported as successfully saved after MySQL
commits the record(s).