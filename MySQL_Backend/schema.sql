CREATE DATABASE IF NOT EXISTS bankpredict_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE bankpredict_db;

CREATE TABLE IF NOT EXISTS prediction_batches (
    batch_id CHAR(36) NOT NULL,
    batch_name VARCHAR(150) NOT NULL,
    total_customers INT NOT NULL DEFAULT 0,
    model_used VARCHAR(150) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (batch_id),
    INDEX idx_batch_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS prediction_history (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    batch_id CHAR(36) NULL,
    request_type VARCHAR(10) NOT NULL,
    customer_index INT NULL,
    customer_hash CHAR(64) NULL,
    age INT NOT NULL,
    job VARCHAR(50) NOT NULL,
    marital VARCHAR(20) NOT NULL,
    education VARCHAR(30) NOT NULL,
    customer_default VARCHAR(10) NOT NULL,
    balance DECIMAL(15, 2) NOT NULL,
    housing VARCHAR(10) NOT NULL,
    loan VARCHAR(10) NOT NULL,
    contact VARCHAR(30) NOT NULL,
    day INT NOT NULL,
    month VARCHAR(15) NOT NULL,
    campaign INT NOT NULL,
    pdays INT NOT NULL,
    previous INT NOT NULL,
    poutcome VARCHAR(30) NOT NULL,
    predicted_subscription VARCHAR(5) NOT NULL,
    subscription_probability_pct DECIMAL(5, 2) NOT NULL,
    priority VARCHAR(10) NOT NULL,
    call_status VARCHAR(20) NOT NULL DEFAULT 'Pending',
    model_used VARCHAR(150) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_prediction_customer_hash (customer_hash),
    INDEX idx_prediction_created_at (created_at),
    INDEX idx_prediction_batch_id (batch_id),
    INDEX idx_prediction_call_status (call_status),
    CONSTRAINT fk_prediction_batch
        FOREIGN KEY (batch_id) REFERENCES prediction_batches(batch_id)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;