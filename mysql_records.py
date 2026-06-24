from contextlib import closing

from waste_ai import WASTE_DATABASE


MYSQL_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "",
}
DATABASE_NAME = "waste_recycling_ai"


class MySQLRecordError(Exception):
    pass


def _mysql_connector():
    try:
        import mysql.connector
    except Exception as exc:
        raise MySQLRecordError(
            "Library mysql-connector-python belum terinstall. "
            "Jalankan: .venv_tf310\\Scripts\\python.exe -m pip install mysql-connector-python"
        ) from exc
    return mysql.connector


def _server_connection():
    mysql = _mysql_connector()
    try:
        return mysql.connect(**MYSQL_CONFIG)
    except Exception as exc:
        raise MySQLRecordError(
            "Tidak bisa terhubung ke MySQL. Pastikan MySQL XAMPP/Laragon sudah menyala."
        ) from exc


def _database_connection():
    mysql = _mysql_connector()
    try:
        return mysql.connect(database=DATABASE_NAME, **MYSQL_CONFIG)
    except Exception as exc:
        raise MySQLRecordError(
            "Database MySQL belum siap. Pastikan MySQL menyala, lalu coba simpan ulang."
        ) from exc


def initialize_database() -> None:
    with closing(_server_connection()) as connection:
        with closing(connection.cursor()) as cursor:
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS {DATABASE_NAME} "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        connection.commit()

    with closing(_database_connection()) as connection:
        with closing(connection.cursor()) as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS waste_types (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    jenis_sampah VARCHAR(50) NOT NULL UNIQUE,
                    harga_per_kg INT NOT NULL,
                    potensi_daur_ulang VARCHAR(20) NOT NULL,
                    rekomendasi_pengolahan TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_records (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    waktu TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    sumber_gambar VARCHAR(30) NOT NULL,
                    jenis_ai VARCHAR(50) NOT NULL,
                    akurasi_ai DECIMAL(5,2) NOT NULL,
                    jenis_akhir VARCHAR(50) NOT NULL,
                    koreksi_manual VARCHAR(10) NOT NULL,
                    kondisi VARCHAR(30) NOT NULL,
                    berat_kg DECIMAL(10,2) NOT NULL,
                    potensi_daur_ulang VARCHAR(20) NOT NULL,
                    harga_dasar_per_kg INT NOT NULL,
                    nilai_ekonomi VARCHAR(30) NOT NULL,
                    rekomendasi_pengolahan TEXT NOT NULL
                )
                """
            )
            _seed_waste_types(cursor)
        connection.commit()


def _seed_waste_types(cursor) -> None:
    query = """
        INSERT INTO waste_types (
            jenis_sampah,
            harga_per_kg,
            potensi_daur_ulang,
            rekomendasi_pengolahan
        )
        VALUES (%s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE
            harga_per_kg = VALUES(harga_per_kg),
            potensi_daur_ulang = VALUES(potensi_daur_ulang),
            rekomendasi_pengolahan = VALUES(rekomendasi_pengolahan)
    """
    rows = [
        (
            waste.label,
            waste.price_per_kg,
            waste.recyclable_potential,
            waste.recommendation,
        )
        for waste in WASTE_DATABASE.values()
    ]
    cursor.executemany(query, rows)

    active_labels = [waste.label for waste in WASTE_DATABASE.values()]
    placeholders = ", ".join(["%s"] * len(active_labels))
    cursor.execute(
        f"DELETE FROM waste_types WHERE jenis_sampah NOT IN ({placeholders})",
        tuple(active_labels),
    )


def save_analysis_record(record: dict) -> None:
    initialize_database()
    with closing(_database_connection()) as connection:
        with closing(connection.cursor()) as cursor:
            cursor.execute(
                """
                INSERT INTO analysis_records (
                    sumber_gambar,
                    jenis_ai,
                    akurasi_ai,
                    jenis_akhir,
                    koreksi_manual,
                    kondisi,
                    berat_kg,
                    potensi_daur_ulang,
                    harga_dasar_per_kg,
                    nilai_ekonomi,
                    rekomendasi_pengolahan
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    record["Sumber Gambar"],
                    record["Jenis AI"],
                    record["Akurasi AI (%)"],
                    record["Jenis Akhir"],
                    record["Koreksi Manual"],
                    record["Kondisi"],
                    record["Berat (kg)"],
                    record["Potensi Daur Ulang"],
                    record["Harga Dasar per kg"],
                    record["Nilai Ekonomi"],
                    record["Rekomendasi Pengolahan"],
                ),
            )
        connection.commit()


def read_latest_mysql_records(limit: int = 5) -> list[dict]:
    initialize_database()
    with closing(_database_connection()) as connection:
        with closing(connection.cursor(dictionary=True)) as cursor:
            cursor.execute(
                """
                SELECT
                    waktu,
                    sumber_gambar,
                    jenis_ai,
                    akurasi_ai,
                    jenis_akhir,
                    koreksi_manual,
                    kondisi,
                    berat_kg,
                    potensi_daur_ulang,
                    harga_dasar_per_kg,
                    nilai_ekonomi,
                    rekomendasi_pengolahan
                FROM analysis_records
                ORDER BY id DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cursor.fetchall()

    return [
        {
            "Waktu": row["waktu"].strftime("%Y-%m-%d %H:%M:%S") if row["waktu"] else "",
            "Sumber Gambar": row["sumber_gambar"],
            "Jenis AI": row["jenis_ai"],
            "Akurasi AI (%)": float(row["akurasi_ai"]),
            "Jenis Akhir": row["jenis_akhir"],
            "Koreksi Manual": row["koreksi_manual"],
            "Kondisi": row["kondisi"],
            "Berat (kg)": float(row["berat_kg"]),
            "Potensi Daur Ulang": row["potensi_daur_ulang"],
            "Harga Dasar per kg": row["harga_dasar_per_kg"],
            "Nilai Ekonomi": row["nilai_ekonomi"],
            "Rekomendasi Pengolahan": row["rekomendasi_pengolahan"],
        }
        for row in rows
    ]
