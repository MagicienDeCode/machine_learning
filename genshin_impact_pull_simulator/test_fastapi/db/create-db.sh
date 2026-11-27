#!/usr/bin/env bash
# Create (or restart if it already exists) the MySQL container "test-api".
set -euo pipefail

CONTAINER_NAME="test-api"
DB_NAME="test-api"
DB_PASSWORD="test-api"
DB_PORT="3306"
MYSQL_IMAGE="mysql:8.0"


if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  echo "Container '$CONTAINER_NAME' exists, restarting..."
  docker restart "$CONTAINER_NAME"
else
  echo "Creating container '$CONTAINER_NAME'..."
  docker run -d \
    --name "$CONTAINER_NAME" \
    -e MYSQL_ROOT_PASSWORD="$DB_PASSWORD" \
    -e MYSQL_DATABASE="$DB_NAME" \
    -p "$DB_PORT":3306 \
    "$MYSQL_IMAGE"
fi

echo "Waiting for MySQL to be ready..."
until docker exec "$CONTAINER_NAME" mysqladmin ping -h 127.0.0.1 -uroot -p"$DB_PASSWORD" --silent >/dev/null 2>&1; do
  sleep 1
done

echo "MySQL is up: mysql://root:$DB_PASSWORD@localhost:$DB_PORT/$DB_NAME"
