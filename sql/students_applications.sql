CREATE TABLE sandbox.students_applications
(
    user_id Float64,
    role Array(String),
    dt String,
) ENGINE = MergeTree()
ORDER BY (user_id);
