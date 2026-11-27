CREATE TABLE users (
    id INT PRIMARY KEY,
    name VARCHAR(50),
    email VARCHAR(100),
    sex CHAR(1),
    phone VARCHAR(15),
    age INT
);

INSERT INTO users (id, name, email, sex, phone, age) VALUES
(1, 'xiang', 'magiciendecode@gmail.com', 'M', '0123456789', 32),
(2, 'kate', 'kate@gmail.com', 'F', '9876543210', NULL),
(3, 'kiki', 'kiki@keoi.com', 'F', '1598746320', 21),
(4, 'lx', 'lx@gmail.com', 'F', '3652987410', 23);

CREATE TABLE jobs (
    id INT PRIMARY KEY,
    company VARCHAR(50),
    job_title VARCHAR(50),
    length_of_year DECIMAL(3,1),
    salary DECIMAL(10,2),
    user_id INT,
    FOREIGN KEY (user_id) REFERENCES users(id)
);

INSERT INTO jobs (id, company, job_title, length_of_year, salary, user_id) VALUES
(1, 'mb', 'sde', 0.5, 1500.00, 1),
(2, 'sp', 'sde', 6.2, 3100.00, 1),
(3, 'bb', 'stage', 0.2, 0.00, 3);